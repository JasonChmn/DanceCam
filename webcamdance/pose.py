"""Wrapper Ultralytics YOLO-pose."""
import numpy as np

_EMPTY = (np.zeros((0, 17, 3), np.float32), np.zeros((0, 4), np.float32), np.zeros(0, np.float32))


class PoseEstimator:
    def __init__(self, weights, cfg):
        import torch
        from ultralytics import YOLO
        self.cfg = cfg
        self.device = 0 if torch.cuda.is_available() else "cpu"
        self.half = self.device != "cpu"
        if self.device == "cpu":
            print("[pose] ATTENTION : CUDA indisponible, inférence CPU.")
        try:
            self.model = YOLO(weights)
        except Exception as e:  # poids yolo26 absents de la version installée
            alt = weights.replace("yolo26", "yolo11")
            if alt == weights:
                raise
            print(f"[pose] {weights} indisponible ({e}); repli sur {alt}")
            self.model = YOLO(alt)
        # Ultralytics récents : 'half' déprécié (warning à chaque appel) au profit de 'quantize'
        from ultralytics.cfg import DEFAULT_CFG_DICT
        if "quantize" in DEFAULT_CFG_DICT:
            self.prec = {"quantize": 16} if self.half else {}
        else:
            self.prec = {"half": self.half}
        self(np.zeros((480, 640, 3), np.uint8))  # warmup

    def __call__(self, frames, imgsz=None):
        """frame BGR ou liste -> liste de (kpts (M,17,3), boxes xyxy (M,4), conf (M,)).
        imgsz : taille d'entrée du réseau (défaut cfg.imgsz) ; tout multiple de 32 convient."""
        if isinstance(frames, np.ndarray):
            frames = [frames]
        res = self.model.predict(frames, imgsz=imgsz or self.cfg.imgsz, conf=self.cfg.det_conf,
                                 device=self.device, verbose=False, **self.prec)
        out = []
        for r in res:
            if r.keypoints is None or len(r.boxes) == 0:
                out.append(_EMPTY)
                continue
            out.append((r.keypoints.data.float().cpu().numpy(),
                        r.boxes.xyxy.float().cpu().numpy(),
                        r.boxes.conf.float().cpu().numpy()))
        return out


def _speed(pose, cfg, n=6):
    """Temps médian (ms) d'une inférence sur une image caméra, après 2 tours de chauffe."""
    import time
    f = np.random.default_rng(0).integers(0, 255, (cfg.cam_h, cfg.cam_w, 3), np.uint8)
    ts = []
    for i in range(n + 2):
        t = time.perf_counter()
        pose(f)
        if i >= 2:
            ts.append((time.perf_counter() - t) * 1e3)
    return float(np.median(ts))


def _apply(cfg, name, pose=None):
    """Applique le profil `name` ; recharge le modèle seulement s'il change. -> PoseEstimator."""
    from .config import PROFILES
    model, cfg.imgsz, cfg.group_imgsz, cfg.fps_cap = PROFILES[name]
    if pose is None or model != cfg.rt_model:
        try:
            pose = PoseEstimator(model, cfg)
            cfg.rt_model = model
        except Exception as e:      # poids absents et pas d'Internet : on garde le modèle de base
            if pose is None:
                if model == cfg.rt_model:
                    raise
                pose = PoseEstimator(cfg.rt_model, cfg)
            print(f"[pose] {model} indisponible ({e}) ; on garde {cfg.rt_model}")
    cfg.profile = name
    return pose


def load_realtime(cfg):
    """Modèle temps réel selon cfg.quality (auto : mesure de la machine)."""
    from .config import AUTO_MAX_MS, PROFILES
    if cfg.model_forced:
        cfg.profile = "manuel"
        return PoseEstimator(cfg.rt_model, cfg)
    if cfg.quality in PROFILES:
        return _apply(cfg, cfg.quality)
    pose = _apply(cfg, "haut")
    ms = _speed(pose, cfg)
    if ms > AUTO_MAX_MS:
        pose = _apply(cfg, "moyen", pose)
        ms = _speed(pose, cfg)
        if ms > AUTO_MAX_MS:
            pose = _apply(cfg, "bas", pose)
            ms = _speed(pose, cfg)
    print(f"[pose] qualité auto : {cfg.profile} ({cfg.rt_model}, {cfg.imgsz} px, {pose.device}, {ms:.0f} ms mesurés)")
    return pose
