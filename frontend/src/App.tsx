import { useCallback, useEffect, useRef, useState } from 'react'
import './App.css'
import type { HealthResponse, HistoryItem, PredictResponse } from './types'

type ViewMode = 'overlay' | 'original' | 'split'

const BOX_COLORS: Record<string, string> = {
  Cardiomegaly: '#f87171',
  'Lung Opacity': '#fbbf24',
  'Pleural effusion': '#38bdf8',
  'Nodule/Mass': '#4ade80',
}

export default function App() {
  const [health, setHealth] = useState<HealthResponse | null>(null)
  const [healthError, setHealthError] = useState(false)
  const [selectedFile, setSelectedFile] = useState<File | null>(null)
  const [previewUrl, setPreviewUrl] = useState<string | null>(null)
  const [isDragging, setIsDragging] = useState(false)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [result, setResult] = useState<PredictResponse | null>(null)
  const [history, setHistory] = useState<HistoryItem[]>([])

  const [showHeatmap, setShowHeatmap] = useState(true)
  const [heatmapOpacity, setHeatmapOpacity] = useState(0.65)
  const [showBoxes, setShowBoxes] = useState(true)
  const [viewMode, setViewMode] = useState<ViewMode>('overlay')
  const fileInputRef = useRef<HTMLInputElement | null>(null)

  const loadHistory = useCallback(async () => {
    try {
      const res = await fetch('/api/history?limit=20')
      if (!res.ok) return
      const data = await res.json()
      setHistory(data.items ?? [])
    } catch {
      // ignore
    }
  }, [])

  useEffect(() => {
    const check = async () => {
      try {
        const res = await fetch('/api/health')
        if (!res.ok) throw new Error('offline')
        const data: HealthResponse = await res.json()
        setHealth(data)
        setHealthError(false)
      } catch {
        setHealthError(true)
      }
    }
    check()
    loadHistory()
  }, [loadHistory])

  const handleSelectFile = (file: File | null) => {
    if (!file) return
    setSelectedFile(file)
    setError(null)
    if (previewUrl) URL.revokeObjectURL(previewUrl)
    const ext = file.name.toLowerCase()
    if (ext.endsWith('.png') || ext.endsWith('.jpg') || ext.endsWith('.jpeg')) {
      setPreviewUrl(URL.createObjectURL(file))
    } else {
      setPreviewUrl(null)
    }
  }

  const handleAnalyze = async () => {
    if (!selectedFile) return
    setLoading(true)
    setError(null)
    try {
      const form = new FormData()
      form.append('file', selectedFile)
      const res = await fetch('/api/predict', {
        method: 'POST',
        body: form,
      })
      const data = await res.json()
      if (!res.ok) {
        throw new Error(data.detail || 'Có lỗi xảy ra khi phân tích ảnh.')
      }
      setResult(data as PredictResponse)
      setShowHeatmap(true)
      setShowBoxes(true)
      loadHistory()
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Không thể kết nối tới Backend API.')
    } finally {
      setLoading(false)
    }
  }

  const handleDeleteHistory = async (id: string) => {
    try {
      const res = await fetch(`/api/history/${id}`, { method: 'DELETE' })
      if (res.ok) {
        setHistory((prev) => prev.filter((item) => item.id !== id))
      }
    } catch {
      // ignore
    }
  }

  const renderStage = (withOverlay: boolean) => {
    if (!result) return null
    const size = result.preview_size || 512
    return (
      <div className="xray-stage">
        <img src={result.original_image} alt="Ảnh X-quang gốc" />
        {withOverlay && showHeatmap && (
          <img
            src={result.gradcam_heatmap}
            alt="Bản đồ nhiệt Grad-CAM"
            style={{ opacity: heatmapOpacity }}
          />
        )}
        {withOverlay && showBoxes && result.boxes.length > 0 && (
          <svg className="bbox-svg" viewBox={`0 0 ${size} ${size}`} preserveAspectRatio="xMidYMid meet">
            {result.boxes.map((b, i) => {
              const color = BOX_COLORS[b.class_name] || '#38bdf8'
              const w = b.x2 - b.x1
              const h = b.y2 - b.y1
              const label = `${b.class_name} ${b.percent}%`
              return (
                <g key={`${b.class_name}-${i}`}>
                  <rect
                    x={b.x1}
                    y={b.y1}
                    width={w}
                    height={h}
                    fill="none"
                    stroke={color}
                    strokeWidth="3"
                  />
                  <rect
                    x={b.x1}
                    y={Math.max(0, b.y1 - 20)}
                    width={Math.min(size - b.x1, label.length * 7.2 + 10)}
                    height="20"
                    fill={color}
                  />
                  <text
                    x={b.x1 + 5}
                    y={Math.max(14, b.y1 - 5)}
                    fill="#091017"
                    fontSize="12"
                    fontWeight="700"
                  >
                    {label}
                  </text>
                </g>
              )
            })}
          </svg>
        )}
      </div>
    )
  }

  return (
    <div className="app">
      <header className="header">
        <div>
          <h1>Hệ thống hỗ trợ phát hiện bất thường trên ảnh X-quang phổi</h1>
          <p className="subtitle">
            Web Demo · DenseNet121 + Grad-CAM{health?.det_loaded ? ' + YOLOv8 Detection' : ''}
          </p>
        </div>
        <div className={`status-pill ${healthError ? 'offline' : health ? 'online' : ''}`}>
          <span className="status-dot" />
          {healthError
            ? 'Backend chưa chạy'
            : health
            ? `${health.cls_loaded ? 'AI sẵn sàng' : 'Chưa có trọng số'} · ${health.gpu_name || health.device.toUpperCase()}`
            : 'Đang kiểm tra...'}
        </div>
      </header>

      <div className="disclaimer">
        <span>⚠️</span>
        <span>
          <strong>Lưu ý y khoa:</strong> Đây là công cụ hỗ trợ nghiên cứu và sàng lọc tham khảo (đồ án tốt nghiệp).
          Bản đồ nhiệt Grad-CAM chỉ minh họa vùng ảnh ảnh hưởng tới dự đoán — <strong>không thay thế chẩn đoán của bác sĩ</strong>.
        </span>
      </div>

      <main className="layout">
        {/* LEFT PANEL */}
        <section className="panel">
          <h2 className="panel-title">1. Tải ảnh X-quang</h2>
          <div
            className={`dropzone ${isDragging ? 'dragging' : ''}`}
            onClick={() => fileInputRef.current?.click()}
            onDragOver={(e) => {
              e.preventDefault()
              setIsDragging(true)
            }}
            onDragLeave={() => setIsDragging(false)}
            onDrop={(e) => {
              e.preventDefault()
              setIsDragging(false)
              handleSelectFile(e.dataTransfer.files?.[0] ?? null)
            }}
          >
            <div className="dropzone-icon">🫁</div>
            <div className="dropzone-text">Bấm chọn hoặc kéo-thả ảnh vào đây</div>
            <div className="dropzone-hint">Hỗ trợ: .dcm, .dicom, .png, .jpg, .jpeg (tối đa 25 MB)</div>
            <input
              ref={fileInputRef}
              type="file"
              accept=".dcm,.dicom,.png,.jpg,.jpeg,image/png,image/jpeg"
              style={{ display: 'none' }}
              onChange={(e) => handleSelectFile(e.target.files?.[0] ?? null)}
            />
          </div>

          {selectedFile && (
            <div className="file-badge">
              <strong>Tệp đã chọn:</strong> {selectedFile.name} ({(selectedFile.size / 1024).toFixed(1)} KB)
            </div>
          )}

          <button
            className="btn-primary"
            disabled={!selectedFile || loading}
            onClick={handleAnalyze}
          >
            {loading ? 'Đang phân tích ảnh...' : 'Phân tích ảnh X-quang'}
          </button>

          {error && <div className="error-box">{error}</div>}

          <div className="control-group">
            <h3 className="panel-title" style={{ marginBottom: 4 }}>2. Tùy chọn hiển thị</h3>
            <div className="view-tabs">
              <button
                className={`view-tab ${viewMode === 'overlay' ? 'active' : ''}`}
                onClick={() => setViewMode('overlay')}
              >
                Lớp phủ
              </button>
              <button
                className={`view-tab ${viewMode === 'original' ? 'active' : ''}`}
                onClick={() => setViewMode('original')}
              >
                Ảnh gốc
              </button>
              <button
                className={`view-tab ${viewMode === 'split' ? 'active' : ''}`}
                onClick={() => setViewMode('split')}
              >
                Song song
              </button>
            </div>

            <label className="toggle-row">
              <span>Hiện bản đồ nhiệt Grad-CAM</span>
              <input
                type="checkbox"
                checked={showHeatmap}
                onChange={(e) => setShowHeatmap(e.target.checked)}
              />
            </label>

            <label className="slider-row">
              <span>Độ mờ Grad-CAM: {Math.round(heatmapOpacity * 100)}%</span>
              <input
                type="range"
                min={0}
                max={1}
                step={0.05}
                value={heatmapOpacity}
                disabled={!showHeatmap}
                onChange={(e) => setHeatmapOpacity(Number(e.target.value))}
              />
            </label>

            <label className="toggle-row">
              <span>Hiện khung khoanh vùng (Box)</span>
              <input
                type="checkbox"
                checked={showBoxes}
                onChange={(e) => setShowBoxes(e.target.checked)}
              />
            </label>

            <p className="box-note">
              {health?.det_loaded
                ? 'Mô hình detection YOLOv8 đã kích hoạt — các vùng nghi ngờ sẽ được vẽ khung chữ nhật.'
                : 'Hiện chưa nạp mô hình detection (models/yolov8_best.pt). Vùng nghi ngờ đang được tô trực quan bằng Grad-CAM.'}
            </p>
          </div>
        </section>

        {/* CENTER PANEL */}
        <section className="panel">
          <h2 className="panel-title">3. Quan sát ảnh & vùng nghi ngờ</h2>
          {!result ? (
            <div className="viewer-empty">
              {previewUrl ? (
                <img
                  src={previewUrl}
                  alt="Xem trước ảnh tải lên"
                  style={{ maxHeight: '360px', maxWidth: '100%', borderRadius: 8 }}
                />
              ) : (
                <>
                  <div style={{ fontSize: 38, opacity: 0.6 }}>🩻</div>
                  <div>Tải ảnh X-quang phổi ở cột trái rồi nhấn <strong>Phân tích ảnh X-quang</strong>.</div>
                  <div style={{ fontSize: 12 }}>Hỗ trợ cả ảnh y tế DICOM (.dcm) và PNG/JPG.</div>
                </>
              )}
            </div>
          ) : (
            <>
              <div className={`viewer-grid ${viewMode === 'split' ? 'split' : ''}`}>
                {viewMode === 'split' && (
                  <div className="viewer-card">
                    <div className="viewer-label">
                      <span>Ảnh gốc ({result.file_format.toUpperCase()})</span>
                      <span>{result.image_width}×{result.image_height}px</span>
                    </div>
                    {renderStage(false)}
                  </div>
                )}
                <div className="viewer-card">
                  <div className="viewer-label">
                    <span>
                      {viewMode === 'original'
                        ? `Ảnh gốc (${result.file_format.toUpperCase()})`
                        : `Grad-CAM: ${result.gradcam_class}`}
                    </span>
                    <span>
                      {result.boxes.length > 0 ? `${result.boxes.length} khung nghi ngờ` : 'Không có box detection'}
                    </span>
                  </div>
                  {renderStage(viewMode !== 'original')}
                </div>
              </div>

              <div className="timing-bar">
                <span>Tiền xử lý: <strong>{result.timings.preprocess_ms} ms</strong></span>
                <span>·</span>
                <span>Suy luận AI: <strong>{result.timings.inference_ms} ms</strong></span>
                <span>·</span>
                <span>Grad-CAM & hậu xử lý: <strong>{result.timings.gradcam_and_post_ms} ms</strong></span>
                <span>·</span>
                <span>Tổng: <strong>{result.timings.total_ms} ms</strong></span>
              </div>
            </>
          )}
        </section>

        {/* RIGHT PANEL */}
        <section className="panel">
          <h2 className="panel-title">4. Kết quả dự đoán</h2>
          {!result ? (
            <p className="muted-empty">Chưa có kết quả phân tích.</p>
          ) : (
            <>
              <div className={`verdict-card ${result.has_abnormality ? 'abnormal' : 'normal'}`}>
                <div className="verdict-title">
                  {result.has_abnormality
                    ? 'Có dấu hiệu bất thường cần kiểm chứng'
                    : 'Chưa vượt ngưỡng bất thường ở 4 lớp mục tiêu'}
                </div>
                <div className="verdict-sub">
                  Nhãn xác suất cao nhất: <strong>{result.top_class}</strong> ({(result.top_prob * 100).toFixed(1)}%)
                </div>
              </div>

              <div className="pred-list">
                {result.predictions.map((p) => (
                  <div className="pred-item" key={p.class_name}>
                    <div className="pred-head">
                      <div className="pred-name">
                        {p.label_vi}
                        <span className="pred-en">{p.class_name}</span>
                      </div>
                      <div className="pred-pct">{p.percent.toFixed(1)}%</div>
                    </div>
                    <div className="bar-track">
                      <div
                        className={`bar-fill ${p.detected ? 'detected' : ''}`}
                        style={{ width: `${Math.min(100, Math.max(0, p.percent))}%` }}
                      />
                      <div
                        className="bar-threshold"
                        style={{ left: `${p.threshold * 100}%` }}
                        title={`Ngưỡng: ${(p.threshold * 100).toFixed(0)}%`}
                      />
                    </div>
                    <div className="pred-meta">
                      <span>Ngưỡng: {(p.threshold * 100).toFixed(0)}%</span>
                      <span className={p.detected ? 'badge-warn' : 'badge-ok'}>
                        {p.detected ? 'Nghi ngờ' : 'Dưới ngưỡng'}
                      </span>
                    </div>
                  </div>
                ))}
              </div>
            </>
          )}

          <div className="control-group">
            <h3 className="panel-title" style={{ marginBottom: 4 }}>Lịch sử ca thử nghiệm</h3>
            {history.length === 0 ? (
              <p className="muted-empty">Chưa có ca nào được lưu.</p>
            ) : (
              <div className="history-list">
                {history.map((h) => (
                  <div className="history-item" key={h.id}>
                    <div className="history-main">
                      <div className="history-file" title={h.filename}>{h.filename}</div>
                      <div className="history-sub">
                        {h.file_format.toUpperCase()} · {h.top_class} ({(h.top_prob * 100).toFixed(1)}%) · {h.timings.total_ms}ms
                      </div>
                    </div>
                    <button
                      className="btn-del"
                      title="Xóa bản ghi"
                      onClick={() => handleDeleteHistory(h.id)}
                    >
                      ✕
                    </button>
                  </div>
                ))}
              </div>
            )}
          </div>
        </section>
      </main>
    </div>
  )
}
