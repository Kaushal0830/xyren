export type TrafficClass = "BENIGN" | "DDoS" | "PortScan" | "BruteForce";

export interface FlowContext {
  flow_id: string;
  timestamp: string;
  src_ip: string;
  dst_ip: string;
  src_port: string;
  dst_port: string;
  source_file: string;
}

export interface FeatureContribution {
  feature: string;
  value: number;
  shap_contribution: number;
  direction: "increases_risk" | "decreases_risk";
  description: string;
}

export interface DetectionResult {
  decided_by: "xgboost_classifier";
  model_version: string;
  predicted_class: TrafficClass;
  is_attack: boolean;
  confidence: number;
  probabilities: Record<string, number>;
  applied_threshold: number | null;
  top_feature_contributions: FeatureContribution[];
  inference_latency_ms: number;
}

export interface AlertExplanation {
  role: "explain_and_recommend_only";
  what_happened: string;
  analyst_action: string;
  provider: string;
  model: string;
  source: "live_llm" | "fallback_template";
  latency_ms: number;
  cached: boolean;
  disclaimer: string;
}

export interface ReplayFlowItem {
  seq_id: number;
  context: FlowContext;
  ground_truth: string;
  raw_label: string;
  features: Record<string, number>;
  detection: DetectionResult;
}

export interface ReplayBatchResponse {
  stream_id: string;
  offset: number;
  limit: number;
  returned: number;
  total_flows: number;
  has_more: boolean;
  batch_inference_ms: number;
  flows: ReplayFlowItem[];
}

export interface StreamSummary {
  id: string;
  name: string;
  description: string;
  total_flows: number;
  ground_truth_counts: Record<string, number>;
  is_custom: boolean;
}

export interface CsvIngestResponse {
  stream_id: string;
  filename: string;
  raw_rows: number;
  clean_flows: number;
  dropped_inf_nan_rows: number;
  dropped_negative_rows: number;
  dropped_duplicate_rows: number;
  dropped_identifier_columns: string[];
  matched_feature_count: number;
  missing_features_defaulted: number;
  has_ground_truth_labels: boolean;
  label_counts: Record<string, number>;
}

export interface AnalyzeResponse {
  context: FlowContext | null;
  detection: DetectionResult;
  explanation: AlertExplanation | null;
}

export type EmailDeliveryMode = "resend_api" | "smtp_live" | "simulated_dry_run";

export interface HealthResponse {
  status: string;
  model_loaded: boolean;
  model_version: string;
  dataset_kind: string;
  feature_count: number;
  thresholds: Record<string, number>;
  llm_provider: string;
  llm_mode: "live_llm" | "fallback_template";
  email_mode: EmailDeliveryMode;
  email_default_recipient: string;
  replay_flows_available: number;
  artifacts_dir: string;
  extra: { llm_model?: string };
}

export interface EmailDispatchRecord {
  sent_at_utc: string;
  status: "sent" | "simulated" | "throttled" | "failed";
  predicted_class: TrafficClass;
  confidence: number;
  recipient: string;
  subject: string;
  delivery_mode: EmailDeliveryMode;
  flow_id: string;
}

export interface EmailAlertResponse {
  status: "sent" | "simulated" | "throttled" | "skipped" | "failed";
  recipient: string;
  subject: string;
  body_preview: string;
  delivery_mode: EmailDeliveryMode;
  sent_at_utc: string;
  cooldown_remaining_seconds: number | null;
  detail: string;
}

export interface EmailStatusResponse {
  smtp_configured: boolean;
  delivery_mode: EmailDeliveryMode;
  default_recipient: string;
  recipient_locked: boolean;
  from_email: string;
  cooldown_seconds: number;
  min_confidence: number;
  sent_count: number;
  recent_history: EmailDispatchRecord[];
}

export interface AlertRecord {
  item: ReplayFlowItem;
  explanation: AlertExplanation | null;
  explanationStatus: "pending" | "ready" | "error";
}

export interface TimelineBucket {
  tick: number;
  timestamp: string;
  BENIGN: number;
  DDoS: number;
  PortScan: number;
  BruteForce: number;
}

export interface PerClassMetrics {
  precision: number;
  recall: number;
  f1: number;
  pr_auc: number;
  roc_auc: number;
  support: number;
}

export interface EvaluationBlock {
  accuracy: number;
  macro_f1: number;
  weighted_f1: number;
  macro_pr_auc: number;
  macro_roc_auc: number;
  benign_false_positive_count: number;
  benign_false_positive_rate: number;
  binary_attack_detection_rate: number;
  per_class: Record<string, PerClassMetrics>;
  confusion_matrix: {
    labels: string[];
    counts: number[][];
    normalized: number[][];
  };
}

export interface FPDriver {
  feature: string;
  description: string;
  mean_positive_shap: number;
  fp_median: number;
  true_benign_median: number;
  true_attack_median: number;
}

export interface FPClassDetail {
  false_positive_count: number;
  class_fpr_over_benign: number;
  share_of_all_fps: number;
  top_driving_features: FPDriver[];
  likely_benign_causes: string[];
  operational_cost: string;
  mitigation_strategies: string[];
}

export interface MetricsApiResponse {
  model_version: string;
  metadata: Record<string, unknown>;
  metrics: {
    dataset_kind: string;
    split_strategy: string;
    production_model: EvaluationBlock;
    baseline_unweighted_model: EvaluationBlock;
    tuned_thresholds: Record<string, number>;
    class_weights: Record<string, number>;
    top_feature_importances: Array<{
      feature: string;
      gain: number;
      normalized_share: number;
      description: string;
    }>;
    cleaning_report: Record<string, unknown>;
  };
  false_positive_analysis: {
    summary: {
      total_benign_test_flows: number;
      total_false_positives: number;
      overall_benign_fpr: number;
      note: string;
    };
    by_predicted_attack: Record<string, FPClassDetail>;
  };
}
