export interface ClassInfo {
  name: string
  label_vi: string
  threshold: number
}

export interface HealthResponse {
  status: string
  cls_loaded: boolean
  det_loaded: boolean
  arch: string
  device: string
  gpu_name: string | null
  classes: ClassInfo[]
  disclaimer: string
}

export interface PredictionItem {
  class_name: string
  label_vi: string
  probability: number
  percent: number
  threshold: number
  detected: boolean
}

export interface BoundingBox {
  class_name: string
  label_vi: string
  confidence: number
  percent: number
  x1: number
  y1: number
  x2: number
  y2: number
}

export interface TimingInfo {
  preprocess_ms: number
  inference_ms: number
  gradcam_and_post_ms: number
  total_ms: number
}

export interface PredictResponse {
  case_id: string
  filename: string
  file_format: string
  image_width: number
  image_height: number
  preview_size: number
  has_abnormality: boolean
  top_class: string
  top_prob: number
  model_name: string
  detection_used: boolean
  predictions: PredictionItem[]
  boxes: BoundingBox[]
  original_image: string
  gradcam_heatmap: string
  gradcam_overlay: string
  gradcam_class: string
  timings: TimingInfo
  disclaimer: string
}

export interface HistoryItem {
  id: string
  filename: string
  file_format: string
  image_width: number
  image_height: number
  has_abnormality: boolean
  top_class: string
  top_prob: number
  predictions: PredictionItem[]
  boxes: BoundingBox[]
  timings: TimingInfo
  model_name: string
  detection_used: boolean
  created_at: string
}
