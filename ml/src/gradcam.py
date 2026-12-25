"""
Module Grad-CAM (Gradient-weighted Class Activation Mapping) cho DenseNet121 / ResNet50.
Dùng chung cho cả đánh giá báo cáo (ml/) và API suy luận Web Demo (backend/).
"""
import cv2
import numpy as np
import torch
import torch.nn.functional as F


class GradCAM:
    def __init__(self, model: torch.nn.Module, target_layer: torch.nn.Module):
        self.model = model
        self.target_layer = target_layer
        self.activations = None
        self.gradients = None
        self._handles = [
            target_layer.register_forward_hook(self._save_activation),
        ]

    def _save_activation(self, module, inp, out):
        # Dùng tensor hook thay vì register_full_backward_hook để tránh lỗi
        # inplace F.relu(features, inplace=True) ngay sau norm5 trong DenseNet121.
        self.activations = out.detach()
        if out.requires_grad:
            out.register_hook(self._save_gradient)

    def _save_gradient(self, grad):
        self.gradients = grad.detach()

    def remove(self):
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def generate(self, input_tensor: torch.Tensor, class_idx: int) -> np.ndarray:
        """
        Trả về bản đồ nhiệt Grad-CAM chuẩn hóa [0, 1] kích thước (H, W)
        khớp với kích thước ảnh đầu vào input_tensor (1, C, H, W).
        """
        self.model.zero_grad(set_to_none=True)
        logits = self.model(input_tensor)
        score = logits[0, class_idx]
        score.backward(retain_graph=False)

        grads = self.gradients          # (1, K, h, w)
        acts = self.activations         # (1, K, h, w)
        weights = grads.mean(dim=(2, 3), keepdim=True)
        cam = (weights * acts).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = F.interpolate(
            cam,
            size=(input_tensor.shape[2], input_tensor.shape[3]),
            mode="bilinear",
            align_corners=False,
        )
        cam_np = cam.squeeze().cpu().numpy()
        cmin, cmax = cam_np.min(), cam_np.max()
        if cmax - cmin > 1e-8:
            cam_np = (cam_np - cmin) / (cmax - cmin)
        else:
            cam_np = np.zeros_like(cam_np)
        return cam_np.astype(np.float32)


def get_target_layer(model: torch.nn.Module, arch: str) -> torch.nn.Module:
    if arch.startswith("densenet"):
        return model.features.norm5
    if arch.startswith("resnet"):
        return model.layer4[-1]
    raise ValueError(f"Unsupported architecture for Grad-CAM: {arch}")


def overlay_heatmap(rgb_image: np.ndarray, cam: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Chồng bản đồ nhiệt JET lên ảnh RGB uint8 (H, W, 3)."""
    h, w = rgb_image.shape[:2]
    cam_resized = cv2.resize(cam, (w, h), interpolation=cv2.INTER_LINEAR)
    heatmap = np.uint8(255 * np.clip(cam_resized, 0.0, 1.0))
    heatmap_bgr = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)
    blended = (1.0 - alpha) * rgb_image.astype(np.float32) + alpha * heatmap_rgb.astype(np.float32)
    return np.clip(blended, 0, 255).astype(np.uint8)
