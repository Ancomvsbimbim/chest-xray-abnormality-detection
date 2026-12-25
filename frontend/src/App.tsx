import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import './App.css'
import type { HealthResponse, HistoryItem, PredictResponse } from './types'

type ViewMode = 'overlay' | 'original' | 'split'

const CLASS_META: Record<string, { label: string; color: string }> = {
  Cardiomegaly: { label: 'Bóng tim to', color: '#fb7185' },
  'Lung Opacity': { label: 'Đám mờ phổi', color: '#fbbf24' },
  'Pleural effusion': { label: 'Tràn dịch màng phổi', color: '#38bdf8' },
  'Nodule/Mass': { label: 'Nốt mờ / khối mờ', color: '#34d399' },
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
  const [heatmapOpacity, setHeatmapOpacity] = useState(0.6)
  const [showBoxes, setShowBoxes] = useState(true)
  const [boxConfMin, setBoxConfMin] = useState(0.25)
  const [viewMode, setViewMode] = useState<ViewMode>('overlay')
  const [hoverClass, setHoverClass] = useState<string | null>(null)
  const fileInputRef = useRef<HTMLInputElement | null>(null)

  const loadHistory = useCallback(async () => {
    try {
      const res = await fetch('/api/history?limit=25')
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

  const visibleBoxes = useMemo(() => {
    if (!result) return []
    return result.boxes.filter((b) => b.confidence >= boxConfMin)
  }, [result, boxConfMin])

  const handleSelectFile = (file: File | null) => {
    if (!file) return
    setSelectedFile(file)
    setError(null)
    if (previewUrl) URL.revokeObjectURL(previewUrl)
    const low = file.name.toLowerCase()
    if (low.endsWith('.png') || low.endsWith('.jpg') || low.endsWith('.jpeg')) {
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
      // Lấy box ở ngưỡng thấp (0.15) để kéo thanh lọc mượt ngay trên trình duyệt
      const res = await fetch('/api/predict?det_conf=0.15', {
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
        {withOverlay && showBoxes && visibleBoxes.length > 0 && (
          <svg className="bbox-svg" viewBox={`0 0 ${size} ${size}`} preserveAspectRatio="xMidYMid meet">
            {visibleBoxes.map((b, i) => {
              const color = CLASS_META[b.class_name]?.color || '#38bdf8'
              const isDim = hoverClass !== null && hoverClass !== b.class_name
              const w = Math.max(1, b.x2 - b.x1)
              const h = Math.max(1, b.y2 - b.y1)
              const label = `${b.class_name} ${b.percent}%`
              const labelW = Math.min(size - b.x1, label.length * 7.2 + 12)
              const labelY = b.y1 >= 22 ? b.y1 - 21 : b.y1
              return (
                <g key={`${b.class_name}-${i}`} opacity={isDim ? 0.2 : 1}>
                  <rect
                    x={b.x1}
                    y={b.y1}
                    width={w}
                    height={h}
                    rx="4"
                    fill={color}
                    fillOpacity={hoverClass === b.class_name ? 0.14 : 0.05}
                    stroke={color}
                    strokeWidth={hoverClass === b.class_name ? 3.5 : 2.5}
                  />
                  <rect
                    x={b.x1}
                    y={labelY}
                    width={labelW}
                    height="20"
                    rx="3"
                    fill={color}
                  />
                  <text
                    x={b.x1 + 6}
                    y={labelY + 14}
                    fill="#071019"
                    fontSize="11.5"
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
        <div className="brand">
          <div className="brand-icon" aria-hidden="true">
            <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.9" strokeLinecap="round" strokeLinejoin="round">
              <path d="M12 4v8" />
              <path d="M9 12c-2.5 0-5 2-5 5.5C4 19.5 5.5 21 7.2 21c1.8 0 2.8-1.2 2.8-3V12Z" />
              <path d="M15 12c2.5 0 5 2 5 5.5 0 2-1.5 3.5-3.2 3.5-1.8 0-2.8-1.2-2.8-3V12Z" />
              <path d="M12 8.5 9.5 11" />
              <path d="M12 8.5 14.5 11" />
            </svg>
          </div>
          <div>
            <h1>Hệ thống hỗ trợ phát hiện bất thường trên ảnh X-quang phổi</h1>
            <div className="subtitle-row">
              <span className="chip">DenseNet121</span>
              <span className="chip">Grad-CAM</span>
              <span className={`chip ${health?.det_loaded ? 'green' : 'neutral'}`}>
                {health?.det_loaded ? 'YOLOv8 BBox Active' : 'YOLOv8 chưa nạp'}
              </span>
              <span className="chip neutral">VinDr-CXR · 4 lớp</span>
            </div>
          </div>
        </div>

        <div className={`status-pill ${healthError ? 'offline' : health ? 'online' : ''}`}>
          <span className="status-dot" />
          {healthError
            ? 'Backend chưa chạy'
            : health
            ? `${health.cls_loaded ? 'Sẵn sàng' : 'Thiếu trọng số'} · ${health.gpu_name || health.device.toUpperCase()}`
            : 'Đang kết nối...'}
        </div>
      </header>

      <div className="disclaimer">
        <span>⚠️</span>
        <span>
          <strong>Khuyến cáo y khoa:</strong> Công cụ chỉ phục vụ nghiên cứu và hỗ trợ sàng lọc tham khảo (đồ án tốt nghiệp).
          Bản đồ nhiệt Grad-CAM và khung YOLOv8 chỉ minh họa vùng nghi ngờ để kiểm chứng — <strong>không thay thế chẩn đoán của bác sĩ</strong>.
        </span>
      </div>

      <main className="layout">
        {/* LEFT PANEL */}
        <section className="panel">
          <div className="panel-header">
            <h2 className="panel-title">1. Tải ảnh X-quang</h2>
          </div>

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
            {previewUrl ? (
              <img src={previewUrl} alt="Preview" className="dropzone-thumb" />
            ) : (
              <div className="dropzone-icon">
                <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
                  <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4" />
                  <polyline points="17 8 12 3 7 8" />
                  <line x1="12" y1="3" x2="12" y2="15" />
                </svg>
              </div>
            )}
            <div className="dropzone-text">
              {selectedFile ? 'Bấm để đổi ảnh khác' : 'Chọn hoặc kéo-thả phim X-quang'}
            </div>
            <div className="dropzone-hint">.dcm, .dicom, .png, .jpg, .jpeg (tối đa 25 MB)</div>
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
              <span className="file-badge-name" title={selectedFile.name}>{selectedFile.name}</span>
              <span>{(selectedFile.size / 1024).toFixed(0)} KB</span>
            </div>
          )}

          <button className="btn-primary" disabled={!selectedFile || loading} onClick={handleAnalyze}>
            {loading && <span className="spinner" />}
            {loading ? 'Đang phân tích ảnh...' : 'Phân tích ảnh X-quang'}
          </button>

          {error && <div className="error-box">{error}</div>}

          <div className="section-divider">
            <h3 className="panel-title">2. Điều khiển lớp phủ</h3>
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

            <label className="switch-row">
              <span>Bản đồ nhiệt Grad-CAM</span>
              <span className="switch">
                <input
                  type="checkbox"
                  checked={showHeatmap}
                  onChange={(e) => setShowHeatmap(e.target.checked)}
                />
                <span className="switch-track" />
              </span>
            </label>

            <label className="slider-row">
              <span className="slider-label">
                <span>Độ mờ Grad-CAM</span>
                <span className="slider-val">{Math.round(heatmapOpacity * 100)}%</span>
              </span>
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

            <label className="switch-row">
              <span>Khung khoanh vùng (YOLOv8)</span>
              <span className="switch">
                <input
                  type="checkbox"
                  checked={showBoxes}
                  onChange={(e) => setShowBoxes(e.target.checked)}
                />
                <span className="switch-track" />
              </span>
            </label>

            <label className="slider-row">
              <span className="slider-label">
                <span>Ngưỡng lọc khung Box</span>
                <span className="slider-val">{Math.round(boxConfMin * 100)}%</span>
              </span>
              <input
                type="range"
                min={0.15}
                max={0.85}
                step={0.05}
                value={boxConfMin}
                disabled={!showBoxes || !health?.det_loaded}
                onChange={(e) => setBoxConfMin(Number(e.target.value))}
              />
            </label>

            <div className="legend">
              {Object.entries(CLASS_META).map(([key, meta]) => (
                <div className="legend-item" key={key}>
                  <span className="legend-swatch" style={{ background: meta.color }} />
                  <span>{meta.label}</span>
                </div>
              ))}
            </div>

            {!health?.det_loaded && (
              <p className="box-note">
                Chưa có trọng số <code>models/yolov8_best.pt</code>. Sau khi huấn luyện xong YOLOv8 và khởi động lại Backend, khung khoanh vùng sẽ tự động hiển thị.
              </p>
            )}
          </div>
        </section>

        {/* CENTER PANEL */}
        <section className="panel">
          <div className="panel-header">
            <h2 className="panel-title">3. Quan sát phim X-quang & vùng nghi ngờ</h2>
            {result && (
              <span className="chip neutral">
                {result.file_format.toUpperCase()} · {result.image_width}×{result.image_height}px
              </span>
            )}
          </div>

          {!result ? (
            <div className="viewer-empty">
              <svg width="46" height="46" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.4" opacity="0.45">
                <rect x="3" y="3" width="18" height="18" rx="3" />
                <path d="M12 6v6" />
                <path d="M9.5 12c-1.8 0-3.5 1.3-3.5 3.6 0 1.4 1 2.4 2.2 2.4 1.2 0 1.8-.9 1.8-2.2V12Z" />
                <path d="M14.5 12c1.8 0 3.5 1.3 3.5 3.6 0 1.4-1 2.4-2.2 2.4-1.2 0-1.8-.9-1.8-2.2V12Z" />
              </svg>
              <div>
                Tải phim X-quang ở cột trái rồi bấm <strong>Phân tích ảnh X-quang</strong>.
              </div>
              <div style={{ fontSize: 12 }}>
                Có thể thử nhanh với các ảnh trong thư mục <code>demo_samples/</code>.
              </div>
            </div>
          ) : (
            <>
              <div className={`viewer-grid ${viewMode === 'split' ? 'split' : ''}`}>
                {viewMode === 'split' && (
                  <div className="viewer-card">
                    <div className="viewer-label">
                      <span>Ảnh gốc ({result.file_format.toUpperCase()})</span>
                      <span>Đối chiếu</span>
                    </div>
                    {renderStage(false)}
                  </div>
                )}
                <div className="viewer-card">
                  <div className="viewer-label">
                    <span>
                      {viewMode === 'original'
                        ? `Ảnh gốc (${result.file_format.toUpperCase()})`
                        : `Grad-CAM: ${CLASS_META[result.gradcam_class]?.label || result.gradcam_class}`}
                    </span>
                    <span>
                      {result.detection_used
                        ? `${visibleBoxes.length} khung YOLOv8 (≥${Math.round(boxConfMin * 100)}%)`
                        : 'Chỉ Grad-CAM'}
                    </span>
                  </div>
                  {renderStage(viewMode !== 'original')}
                </div>
              </div>

              <div className="timing-grid">
                <div className="timing-card">
                  <div className="timing-label">Tiền xử lý</div>
                  <div className="timing-val">{result.timings.preprocess_ms} ms</div>
                </div>
                <div className="timing-card">
                  <div className="timing-label">Suy luận AI</div>
                  <div className="timing-val">{result.timings.inference_ms} ms</div>
                </div>
                <div className="timing-card">
                  <div className="timing-label">Grad-CAM & Box</div>
                  <div className="timing-val">{result.timings.gradcam_and_post_ms} ms</div>
                </div>
                <div className="timing-card">
                  <div className="timing-label">Tổng thời gian</div>
                  <div className="timing-val" style={{ color: 'var(--accent)' }}>
                    {result.timings.total_ms} ms
                  </div>
                </div>
              </div>
            </>
          )}
        </section>

        {/* RIGHT PANEL */}
        <section className="panel">
          <div className="panel-header">
            <h2 className="panel-title">4. Kết quả sàng lọc</h2>
          </div>

          {!result ? (
            <p className="muted-empty">Chưa có kết quả. Hãy tải ảnh và chạy phân tích.</p>
          ) : (
            <>
              <div className={`verdict-card ${result.has_abnormality ? 'abnormal' : 'normal'}`}>
                <div className="verdict-icon">{result.has_abnormality ? '⚠️' : '✅'}</div>
                <div>
                  <div className="verdict-title">
                    {result.has_abnormality
                      ? 'Phát hiện dấu hiệu bất thường'
                      : 'Chưa vượt ngưỡng bất thường'}
                  </div>
                  <div className="verdict-sub">
                    Cao nhất: <strong>{CLASS_META[result.top_class]?.label || result.top_class}</strong> ({(result.top_prob * 100).toFixed(1)}%)
                  </div>
                </div>
              </div>

              <div className="pred-list">
                {result.predictions.map((p) => {
                  const color = CLASS_META[p.class_name]?.color || '#38bdf8'
                  return (
                    <div
                      className={`pred-item ${hoverClass === p.class_name ? 'highlighted' : ''}`}
                      key={p.class_name}
                      onMouseEnter={() => setHoverClass(p.class_name)}
                      onMouseLeave={() => setHoverClass(null)}
                    >
                      <div className="pred-head">
                        <div className="pred-title-wrap">
                          <span className="pred-dot" style={{ background: color }} />
                          <div className="pred-name">
                            {p.label_vi}
                            <span className="pred-en">{p.class_name}</span>
                          </div>
                        </div>
                        <div className="pred-pct" style={{ color: p.detected ? color : 'var(--text)' }}>
                          {p.percent.toFixed(1)}%
                        </div>
                      </div>
                      <div className="bar-track">
                        <div
                          className="bar-fill"
                          style={{
                            width: `${Math.min(100, Math.max(0, p.percent))}%`,
                            background: color,
                            opacity: p.detected ? 1 : 0.45,
                          }}
                        />
                        <div
                          className="bar-threshold"
                          style={{ left: `${p.threshold * 100}%` }}
                          title={`Ngưỡng: ${(p.threshold * 100).toFixed(0)}%`}
                        />
                      </div>
                      <div className="pred-meta">
                        <span>Ngưỡng: {(p.threshold * 100).toFixed(0)}%</span>
                        <span className={`pill-status ${p.detected ? 'warn' : 'ok'}`}>
                          {p.detected ? 'Nghi ngờ' : 'Dưới ngưỡng'}
                        </span>
                      </div>
                    </div>
                  )
                })}
              </div>

              {result.detection_used && (
                <div className="section-divider">
                  <h3 className="panel-title">Vùng khoanh YOLOv8 ({visibleBoxes.length})</h3>
                  {visibleBoxes.length === 0 ? (
                    <p className="muted-empty">Không có khung nào vượt ngưỡng {Math.round(boxConfMin * 100)}%.</p>
                  ) : (
                    <div className="det-chips">
                      {visibleBoxes.map((b, i) => {
                        const color = CLASS_META[b.class_name]?.color || '#38bdf8'
                        return (
                          <div
                            className="det-row"
                            key={`det-${i}`}
                            onMouseEnter={() => setHoverClass(b.class_name)}
                            onMouseLeave={() => setHoverClass(null)}
                          >
                            <span style={{ display: 'flex', alignItems: 'center', gap: 7 }}>
                              <span className="pred-dot" style={{ background: color }} />
                              <span>{b.label_vi}</span>
                            </span>
                            <strong style={{ color }}>{b.percent}%</strong>
                          </div>
                        )
                      })}
                    </div>
                  )}
                </div>
              )}
            </>
          )}

          <div className="section-divider">
            <h3 className="panel-title">Lịch sử ca thử nghiệm</h3>
            {history.length === 0 ? (
              <p className="muted-empty">Chưa có ca nào được lưu.</p>
            ) : (
              <div className="history-list">
                {history.map((h) => (
                  <div className="history-item" key={h.id}>
                    <span className={`hist-dot ${h.has_abnormality ? 'abn' : 'ok'}`} />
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
