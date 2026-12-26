"""Async SMTP email alerting for Xyren NDR attack notifications.

Design principles:
- Never runs on the inline XGBoost hot path (invoked asynchronously only on flagged attacks).
- Guards against DDoS / PortScan inbox storms via per-attack-class cooldown throttling
  and a minimum confidence floor for automatic dispatches (manual escalations can pass force=True).
- Uses stdlib `smtplib` + `EmailMessage` executed inside `asyncio.to_thread(...)` so
  blocking network I/O never stalls FastAPI's event loop.
- When SMTP_HOST is not configured, operates in transparent `simulated_dry_run` mode,
  constructing the exact email subject & body preview and recording it in dispatch history
  so the feature is verifiable out of the box without credentials.
"""

from __future__ import annotations

import asyncio
from collections import deque
from datetime import datetime, timezone
from email.message import EmailMessage
import html
import logging
import re
import smtplib
import time

import httpx

from backend.app.config import Settings
from backend.app.schemas import (
    EmailAlertRequest,
    EmailAlertResponse,
    EmailDispatchRecord,
    EmailStatusResponse,
)

logger = logging.getLogger("xyren.notifier")

EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")

SEVERITY_BY_CLASS: dict[str, str] = {
    "DDoS": "CRITICAL",
    "BruteForce": "HIGH",
    "PortScan": "MEDIUM",
    "BENIGN": "INFO",
}


def is_valid_email(addr: str) -> bool:
    return bool(addr and EMAIL_RE.match(addr.strip()))


def build_alert_email(
    req: EmailAlertRequest,
    from_addr: str,
    to_addr: str,
) -> tuple[EmailMessage, str, str, str]:
    """Build a structured RFC-5322 email (plain text + HTML) keeping ML verdict & LLM advice separated."""
    det = req.detection
    exp = req.explanation
    ctx = req.context
    severity = SEVERITY_BY_CLASS.get(det.predicted_class, "HIGH")

    src = f"{ctx.src_ip}:{ctx.src_port}" if ctx else "unknown"
    dst = f"{ctx.dst_ip}:{ctx.dst_port}" if ctx else "unknown"
    ts = ctx.timestamp if (ctx and ctx.timestamp) else datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    subject = (
        f"[XYREN NDR][{severity}] {det.predicted_class} Alert "
        f"({det.confidence * 100:.1f}% conf) — {src} -> {dst}"
    )

    drivers_lines = [
        f"  - {d.feature}: {d.value:g} (SHAP {d.shap_contribution:+.3f}, {d.description})"
        for d in det.top_feature_contributions[:5]
    ]
    drivers_text = "\n".join(drivers_lines) if drivers_lines else "  - (not provided)"

    syn = req.features.get("SYN Flag Count", 0)
    ack = req.features.get("ACK Flag Count", 0)
    rst = req.features.get("RST Flag Count", 0)
    psh = req.features.get("PSH Flag Count", 0)
    fwd_pkts = req.features.get("Total Fwd Packets", 0)
    bwd_pkts = req.features.get("Total Backward Packets", 0)
    pkt_rate = req.features.get("Flow Packets/s", 0)

    what_happened = exp.what_happened if exp else "Explanation not yet generated for this alert."
    analyst_action = exp.analyst_action if exp else "Inspect flow telemetry in Xyren console and triage per SOC playbook."
    advisor_source = f"{exp.provider} ({exp.model})" if exp else "none"

    plain_body = (
        f"XYREN NDR — NETWORK INTRUSION ALERT\n"
        f"{'=' * 62}\n"
        f"Severity:   {severity}\n"
        f"Timestamp:  {ts}\n"
        f"Endpoints:  {src} -> {dst} (excluded from ML feature vector)\n\n"
        f"[1] DETECTION VERDICT (DECIDED SOLELY BY XGBOOST)\n"
        f"  Predicted Class:   {det.predicted_class}\n"
        f"  Confidence:        {det.confidence * 100:.2f}%\n"
        f"  Applied Threshold: {det.applied_threshold if det.applied_threshold is not None else 'n/a'}\n"
        f"  Model Version:     {det.model_version}\n"
        f"  TCP Flags:         SYN={syn:g}, ACK={ack:g}, RST={rst:g}, PSH={psh:g}\n"
        f"  Flow Volume:       Fwd={fwd_pkts:g} pkts, Bwd={bwd_pkts:g} pkts, Rate={pkt_rate:,.1f} pkt/s\n"
        f"  Top TreeSHAP Drivers:\n"
        f"{drivers_text}\n\n"
        f"[2] SOC TRIAGE ADVISOR (EXPLAIN & RECOMMEND ONLY)\n"
        f"  What happened:  {what_happened}\n"
        f"  Analyst action: {analyst_action}\n"
        f"  Advisor source: {advisor_source}\n"
        f"  Guardrail:      Explanation and triage guidance only; detection was made independently by XGBoost.\n"
    )

    drivers_html = "".join(
        f"<tr><td style='padding:4px 8px;border-bottom:1px solid #222733;font-family:monospace;'>{html.escape(d.feature)}</td>"
        f"<td style='padding:4px 8px;border-bottom:1px solid #222733;font-family:monospace;text-align:right;'>{d.value:g}</td>"
        f"<td style='padding:4px 8px;border-bottom:1px solid #222733;font-family:monospace;text-align:right;'>{d.shap_contribution:+.3f}</td></tr>"
        for d in det.top_feature_contributions[:5]
    )

    html_body = f"""<!doctype html>
<html>
<body style="margin:0;padding:20px;background:#090b0e;color:#eef1f6;font-family:Inter,Arial,sans-serif;font-size:13px;">
  <div style="max-width:640px;margin:0 auto;background:#101318;border:1px solid #282f3e;border-radius:6px;overflow:hidden;">
    <div style="padding:14px 18px;background:#151921;border-bottom:1px solid #222733;">
      <strong style="letter-spacing:0.06em;">XYREN NDR</strong>
      <span style="margin-left:10px;padding:2px 7px;border-radius:3px;background:rgba(229,72,77,0.16);color:#f38b8f;font-family:monospace;font-size:11px;font-weight:700;">
        {html.escape(severity)} · {html.escape(det.predicted_class)}
      </span>
    </div>
    <div style="padding:16px 18px;">
      <div style="font-family:monospace;font-size:12px;color:#98a2b3;margin-bottom:14px;">
        {html.escape(src)} &rarr; {html.escape(dst)} &middot; {html.escape(ts)}
      </div>

      <div style="font-family:monospace;font-size:11px;color:#4ea1d3;text-transform:uppercase;letter-spacing:0.08em;margin-bottom:6px;">
        01 · Detection Verdict (Decided by XGBoost)
      </div>
      <div style="background:#0c0f14;border:1px solid #222733;border-radius:4px;padding:10px 12px;margin-bottom:14px;">
        <div><strong>Class:</strong> {html.escape(det.predicted_class)} &nbsp;|&nbsp; <strong>Confidence:</strong> {det.confidence * 100:.2f}% &nbsp;|&nbsp; <strong>Model:</strong> {html.escape(det.model_version)}</div>
        <div style="margin-top:6px;font-family:monospace;font-size:12px;color:#98a2b3;">
          SYN={syn:g} ACK={ack:g} RST={rst:g} PSH={psh:g} &middot; Fwd={fwd_pkts:g} Bwd={bwd_pkts:g} &middot; {pkt_rate:,.1f} pkt/s
        </div>
        <table style="width:100%;border-collapse:collapse;margin-top:8px;font-size:12px;">
          <thead>
            <tr style="color:#6b7689;text-align:left;">
              <th style="padding:4px 8px;border-bottom:1px solid #222733;">Feature</th>
              <th style="padding:4px 8px;border-bottom:1px solid #222733;text-align:right;">Value</th>
              <th style="padding:4px 8px;border-bottom:1px solid #222733;text-align:right;">SHAP</th>
            </tr>
          </thead>
          <tbody>{drivers_html}</tbody>
        </table>
      </div>

      <div style="font-family:monospace;font-size:11px;color:#98a2b3;text-transform:uppercase;letter-spacing:0.08em;margin-bottom:6px;">
        02 · SOC Triage Advisor (Explain &amp; Recommend Only)
      </div>
      <div style="background:#0c0f14;border:1px solid #222733;border-left:3px solid #8c9bb5;border-radius:4px;padding:10px 12px;margin-bottom:8px;">
        <div style="font-family:monospace;font-size:10px;color:#6b7689;text-transform:uppercase;">What Happened</div>
        <div style="margin-top:3px;line-height:1.5;">{html.escape(what_happened)}</div>
      </div>
      <div style="background:#0c0f14;border:1px solid #222733;border-left:3px solid #2ba876;border-radius:4px;padding:10px 12px;">
        <div style="font-family:monospace;font-size:10px;color:#6b7689;text-transform:uppercase;">Recommended Analyst Action</div>
        <div style="margin-top:3px;line-height:1.5;">{html.escape(analyst_action)}</div>
      </div>
      <div style="margin-top:12px;font-size:11px;color:#6b7689;">
        Advisor: {html.escape(advisor_source)} &middot; Explanation and response guidance only; detection was made independently by XGBoost.
      </div>
    </div>
  </div>
</body>
</html>"""

    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = from_addr
    msg["To"] = to_addr
    msg.set_content(plain_body)
    msg.add_alternative(html_body, subtype="html")
    return msg, subject, plain_body, html_body


class EmailAlertNotifier:
    """Rate-limited, async email alert dispatcher (Resend HTTPS API, SMTP, or dry-run)."""

    def __init__(self, cfg: Settings) -> None:
        self.cfg = cfg
        self._last_sent_mono: dict[str, float] = {}
        self._history: deque[EmailDispatchRecord] = deque(maxlen=50)
        self._sent_count: int = 0

    @property
    def delivery_mode(self) -> str:
        if self.cfg.resend_configured:
            return "resend_api"
        if self.cfg.smtp_configured:
            return "smtp_live"
        return "simulated_dry_run"

    @property
    def is_live_delivery(self) -> bool:
        return self.delivery_mode in ("resend_api", "smtp_live")

    @property
    def recipient_locked(self) -> bool:
        return bool(self.cfg.alert_email_lock_recipient and self.cfg.alert_email_to.strip())

    def status(self) -> EmailStatusResponse:
        return EmailStatusResponse(
            smtp_configured=self.is_live_delivery,
            delivery_mode=self.delivery_mode,  # type: ignore[arg-type]
            default_recipient=self.cfg.alert_email_to.strip(),
            recipient_locked=self.recipient_locked,
            from_email=self.cfg.effective_from_email,
            cooldown_seconds=self.cfg.alert_email_cooldown_seconds,
            min_confidence=self.cfg.alert_email_min_confidence,
            sent_count=self._sent_count,
            recent_history=list(self._history),
        )

    def history(self) -> list[EmailDispatchRecord]:
        return list(self._history)

    async def _send_resend_async(
        self,
        *,
        from_addr: str,
        to_addr: str,
        subject: str,
        plain_body: str,
        html_body: str,
    ) -> str:
        url = "https://api.resend.com/emails"
        headers = {
            "Authorization": f"Bearer {self.cfg.resend_api_key.strip()}",
            "Content-Type": "application/json",
        }
        payload = {
            "from": from_addr,
            "to": [to_addr],
            "subject": subject,
            "text": plain_body,
            "html": html_body,
        }
        async with httpx.AsyncClient(timeout=12.0) as client:
            resp = await client.post(url, headers=headers, json=payload)
            if resp.status_code >= 400:
                raise RuntimeError(f"Resend HTTP {resp.status_code}: {resp.text[:220]}")
            data = resp.json()
            return str(data.get("id", "queued"))

    def _send_smtp_sync(self, msg: EmailMessage) -> None:
        timeout = 12
        if self.cfg.smtp_use_ssl:
            with smtplib.SMTP_SSL(self.cfg.smtp_host, self.cfg.smtp_port, timeout=timeout) as server:
                if self.cfg.smtp_user and self.cfg.smtp_password:
                    server.login(self.cfg.smtp_user, self.cfg.smtp_password)
                server.send_message(msg)
        else:
            with smtplib.SMTP(self.cfg.smtp_host, self.cfg.smtp_port, timeout=timeout) as server:
                server.ehlo()
                if self.cfg.smtp_use_tls:
                    server.starttls()
                    server.ehlo()
                if self.cfg.smtp_user and self.cfg.smtp_password:
                    server.login(self.cfg.smtp_user, self.cfg.smtp_password)
                server.send_message(msg)

    async def send_alert(self, req: EmailAlertRequest) -> EmailAlertResponse:
        now_utc = datetime.now(timezone.utc).isoformat()
        det = req.detection
        if self.recipient_locked:
            recipient = self.cfg.alert_email_to.strip()
        else:
            recipient = (req.recipient or self.cfg.alert_email_to or "").strip()

        if not det.is_attack and not req.force:
            return EmailAlertResponse(
                status="skipped",
                recipient=recipient,
                subject="",
                body_preview="",
                delivery_mode=self.delivery_mode,  # type: ignore[arg-type]
                sent_at_utc=now_utc,
                detail="Benign flow skipped (email alerts are only dispatched for detected attacks).",
            )

        if not is_valid_email(recipient):
            return EmailAlertResponse(
                status="failed",
                recipient=recipient,
                subject="",
                body_preview="",
                delivery_mode=self.delivery_mode,  # type: ignore[arg-type]
                sent_at_utc=now_utc,
                detail="No valid recipient email provided. Enter a recipient address or set ALERT_EMAIL_TO in .env.",
            )

        if not req.force and det.confidence < self.cfg.alert_email_min_confidence:
            return EmailAlertResponse(
                status="skipped",
                recipient=recipient,
                subject="",
                body_preview="",
                delivery_mode=self.delivery_mode,  # type: ignore[arg-type]
                sent_at_utc=now_utc,
                detail=(
                    f"Confidence {det.confidence:.1%} is below auto-alert floor "
                    f"({self.cfg.alert_email_min_confidence:.0%}). Use manual send to override."
                ),
            )

        # Per-class cooldown guard against inbox storms during DDoS / PortScan bursts
        now_mono = time.monotonic()
        cooldown = max(0, int(self.cfg.alert_email_cooldown_seconds))
        last_sent = self._last_sent_mono.get(det.predicted_class)
        if not req.force and last_sent is not None and cooldown > 0:
            elapsed = now_mono - last_sent
            if elapsed < cooldown:
                remaining = round(cooldown - elapsed, 1)
                rec = EmailDispatchRecord(
                    sent_at_utc=now_utc,
                    status="throttled",
                    predicted_class=det.predicted_class,
                    confidence=det.confidence,
                    recipient=recipient,
                    subject=f"[COOLDOWN] {det.predicted_class} alert suppressed ({remaining}s left)",
                    delivery_mode=self.delivery_mode,  # type: ignore[arg-type]
                    flow_id=req.context.flow_id if req.context else "unknown",
                )
                self._history.appendleft(rec)
                return EmailAlertResponse(
                    status="throttled",
                    recipient=recipient,
                    subject=rec.subject,
                    body_preview="",
                    delivery_mode=self.delivery_mode,  # type: ignore[arg-type]
                    sent_at_utc=now_utc,
                    cooldown_remaining_seconds=remaining,
                    detail=f"Per-class cooldown active for {det.predicted_class} ({remaining}s remaining).",
                )

        msg, subject, plain_body, html_body = build_alert_email(
            req,
            self.cfg.effective_from_email,
            recipient,
        )

        if self.cfg.resend_configured:
            try:
                msg_id = await self._send_resend_async(
                    from_addr=self.cfg.effective_from_email,
                    to_addr=recipient,
                    subject=subject,
                    plain_body=plain_body,
                    html_body=html_body,
                )
                self._last_sent_mono[det.predicted_class] = now_mono
                self._sent_count += 1
                self._history.appendleft(
                    EmailDispatchRecord(
                        sent_at_utc=now_utc,
                        status="sent",
                        predicted_class=det.predicted_class,
                        confidence=det.confidence,
                        recipient=recipient,
                        subject=subject,
                        delivery_mode="resend_api",
                        flow_id=req.context.flow_id if req.context else "unknown",
                    )
                )
                return EmailAlertResponse(
                    status="sent",
                    recipient=recipient,
                    subject=subject,
                    body_preview=plain_body,
                    delivery_mode="resend_api",
                    sent_at_utc=now_utc,
                    detail=f"Real email delivered to {recipient} via Resend HTTPS API (id: {msg_id}).",
                )
            except Exception as exc:
                logger.warning("Resend alert delivery failed for %s: %s", recipient, exc)
                self._history.appendleft(
                    EmailDispatchRecord(
                        sent_at_utc=now_utc,
                        status="failed",
                        predicted_class=det.predicted_class,
                        confidence=det.confidence,
                        recipient=recipient,
                        subject=subject,
                        delivery_mode="resend_api",
                        flow_id=req.context.flow_id if req.context else "unknown",
                    )
                )
                return EmailAlertResponse(
                    status="failed",
                    recipient=recipient,
                    subject=subject,
                    body_preview=plain_body,
                    delivery_mode="resend_api",
                    sent_at_utc=now_utc,
                    detail=f"Resend delivery error: {exc}",
                )

        if self.cfg.smtp_configured:
            try:
                await asyncio.to_thread(self._send_smtp_sync, msg)
                self._last_sent_mono[det.predicted_class] = now_mono
                self._sent_count += 1
                self._history.appendleft(
                    EmailDispatchRecord(
                        sent_at_utc=now_utc,
                        status="sent",
                        predicted_class=det.predicted_class,
                        confidence=det.confidence,
                        recipient=recipient,
                        subject=subject,
                        delivery_mode="smtp_live",
                        flow_id=req.context.flow_id if req.context else "unknown",
                    )
                )
                return EmailAlertResponse(
                    status="sent",
                    recipient=recipient,
                    subject=subject,
                    body_preview=plain_body,
                    delivery_mode="smtp_live",
                    sent_at_utc=now_utc,
                    detail=f"Alert email delivered to {recipient} via {self.cfg.smtp_host}.",
                )
            except Exception as exc:
                logger.warning("SMTP alert delivery failed for %s: %s", recipient, exc)
                self._history.appendleft(
                    EmailDispatchRecord(
                        sent_at_utc=now_utc,
                        status="failed",
                        predicted_class=det.predicted_class,
                        confidence=det.confidence,
                        recipient=recipient,
                        subject=subject,
                        delivery_mode="smtp_live",
                        flow_id=req.context.flow_id if req.context else "unknown",
                    )
                )
                return EmailAlertResponse(
                    status="failed",
                    recipient=recipient,
                    subject=subject,
                    body_preview=plain_body,
                    delivery_mode="smtp_live",
                    sent_at_utc=now_utc,
                    detail=f"SMTP delivery error: {exc}",
                )

        # Transparent dry-run simulation when SMTP_HOST is not configured
        self._last_sent_mono[det.predicted_class] = now_mono
        self._sent_count += 1
        self._history.appendleft(
            EmailDispatchRecord(
                sent_at_utc=now_utc,
                status="simulated",
                predicted_class=det.predicted_class,
                confidence=det.confidence,
                recipient=recipient,
                subject=subject,
                delivery_mode="simulated_dry_run",
                flow_id=req.context.flow_id if req.context else "unknown",
            )
        )
        return EmailAlertResponse(
            status="simulated",
            recipient=recipient,
            subject=subject,
            body_preview=plain_body,
            delivery_mode="simulated_dry_run",
            sent_at_utc=now_utc,
            detail=(
                "Simulated dry-run (neither RESEND_API_KEY nor SMTP credentials set). "
                "Add RESEND_API_KEY (recommended on Railway) or SMTP_* in environment variables for real email delivery."
            ),
        )
