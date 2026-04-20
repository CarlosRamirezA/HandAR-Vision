"""
=============================================================================
  Hand Tracking AR — Planetas + Detección de Objetos + 2 Manos
  MediaPipe Tasks API  ·  OpenCV  ·  Matplotlib  ·  YOLOv8
=============================================================================

INSTALACIÓN
───────────
    pip install mediapipe opencv-python matplotlib numpy ultralytics

  ultralytics descarga el modelo YOLOv8n (~6 MB) automáticamente.
  hand_landmarker.task (~8 MB) también se descarga al primer inicio.

CONTROLES  (ventana cámara o ventana 3D)
─────────────────────────────────────────
  1-9   → seleccionar planeta  (1=Mercurio … 9=Sol)
  0     → Sistema Solar animado (en la ventana 3D)
  C     → limpiar rastro 3D
  Q/ESC → salir

GESTOS
──────
  1 mano  + índice arriba        → dibuja rastro naranja en 3D
  2 manos + AMBOS índices arriba → planeta AR entre las puntas de los dedos
  2 manos (siempre)              → líneas arcoíris entre dedos (entrelazado)
  Agarra un objeto               → YOLO identifica qué es (taza, móvil, ...)
=============================================================================
"""

# ─── Importaciones ────────────────────────────────────────────────────────────
import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D          # noqa: F401
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import threading
from collections import deque
import urllib.request
import os
import time
import math

# ─── YOLO (opcional) ─────────────────────────────────────────────────────────
try:
    from ultralytics import YOLO as _YOLO
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False
    print("[WARN] ultralytics no instalado → detección de objetos desactivada.")
    print("       Instálalo con:  pip install ultralytics")

# ─── Modelo MediaPipe ─────────────────────────────────────────────────────────
MODEL_FILENAME = "hand_landmarker.task"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)

def ensure_model():
    if not os.path.exists(MODEL_FILENAME):
        print(f"[INFO] Descargando '{MODEL_FILENAME}' (~8 MB)...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_FILENAME)
        print("[INFO] Modelo descargado.")
    else:
        print(f"[INFO] Modelo '{MODEL_FILENAME}' listo.")

# ─── Topología de la mano ─────────────────────────────────────────────────────
HAND_CONNECTIONS = frozenset([
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (5,9),(9,10),(10,11),(11,12),
    (9,13),(13,14),(14,15),(15,16),
    (13,17),(17,18),(18,19),(19,20),
    (0,17),
])
FINGER_TIPS = [4, 8, 12, 16, 20]

# Colores arcoíris para las líneas de entrelazado entre dedos (BGR / RGB norm)
INTERLINK_BGR = [(0,0,220),(0,140,255),(0,210,210),(30,190,30),(255,80,0)]
INTERLINK_MPL = [(0.9,0.1,0.1),(1.0,0.55,0.0),(0.2,0.85,0.85),(0.1,0.8,0.1),(0.2,0.4,1.0)]

# Colores de cada mano (BGR)
HAND_COLORS_BGR = [(0, 210, 30), (30, 30, 210)]

# ─── Planetas ─────────────────────────────────────────────────────────────────
PLANETS = {
    '1': {'name':'Mercurio','color':(0.62,0.62,0.62),'rel_size':0.38,'ring':False},
    '2': {'name':'Venus',   'color':(0.90,0.73,0.33),'rel_size':0.95,'ring':False},
    '3': {'name':'Tierra',  'color':(0.17,0.42,0.73),'rel_size':1.00,'ring':False,
          'land_color':(0.13,0.55,0.13)},
    '4': {'name':'Marte',   'color':(0.77,0.27,0.06),'rel_size':0.53,'ring':False},
    '5': {'name':'Júpiter', 'color':(0.79,0.55,0.23),'rel_size':2.50,'ring':False,
          'band_color':(0.45,0.28,0.10)},
    '6': {'name':'Saturno', 'color':(0.90,0.83,0.57),'rel_size':2.10,'ring':True,
          'ring_color':(0.79,0.67,0.30),'ring_tilt':'flat'},
    '7': {'name':'Urano',   'color':(0.49,0.91,0.91),'rel_size':1.50,'ring':True,
          'ring_color':(0.60,0.95,0.95),'ring_tilt':'side'},
    '8': {'name':'Neptuno', 'color':(0.25,0.33,0.82),'rel_size':1.40,'ring':False},
    '9': {'name':'Sol',     'color':(1.00,0.88,0.00),'rel_size':4.00,'ring':False,'glow':True},
    '0': {'name':'Sist. Solar','color':(1.0,1.0,1.0),'rel_size':1.0,'ring':False},
}

# ─── Cuerpos del Sistema Solar (modo animado) ─────────────────────────────────
SOLAR_BODIES = [
    {'name':'Sol',     'color':(1.0,0.87,0.0),  'r':0.048,'orbit':0.00,'speed':0.0, 'glow':True},
    {'name':'Mercurio','color':(0.62,0.62,0.62),'r':0.007,'orbit':0.13,'speed':9.0},
    {'name':'Venus',   'color':(0.90,0.73,0.33),'r':0.013,'orbit':0.20,'speed':6.5},
    {'name':'Tierra',  'color':(0.17,0.42,0.73),'r':0.014,'orbit':0.28,'speed':5.0,
     'land_color':(0.13,0.55,0.13)},
    {'name':'Marte',   'color':(0.77,0.27,0.06),'r':0.010,'orbit':0.38,'speed':3.5},
    {'name':'Júpiter', 'color':(0.79,0.55,0.23),'r':0.028,'orbit':0.54,'speed':1.5,
     'band_color':(0.45,0.28,0.10)},
    {'name':'Saturno', 'color':(0.90,0.83,0.57),'r':0.024,'orbit':0.68,'speed':0.95,
     'ring':True,'ring_color':(0.79,0.67,0.30),'ring_tilt':'flat'},
    {'name':'Urano',   'color':(0.49,0.91,0.91),'r':0.020,'orbit':0.80,'speed':0.65,
     'ring':True,'ring_color':(0.60,0.95,0.95),'ring_tilt':'side'},
    {'name':'Neptuno', 'color':(0.25,0.33,0.82),'r':0.018,'orbit':0.90,'speed':0.50},
]

# ─── Traducciones COCO → Español ─────────────────────────────────────────────
COCO_ES = {
    'person':'Persona','bicycle':'Bicicleta','car':'Coche','motorcycle':'Moto',
    'airplane':'Avión','bus':'Bus','train':'Tren','truck':'Camión','boat':'Barco',
    'traffic light':'Semáforo','fire hydrant':'Hidrante','stop sign':'Stop',
    'bench':'Banco','bird':'Pájaro','cat':'Gato','dog':'Perro','horse':'Caballo',
    'cow':'Vaca','elephant':'Elefante','bear':'Oso','zebra':'Cebra',
    'backpack':'Mochila','umbrella':'Paraguas','handbag':'Bolso','tie':'Corbata',
    'suitcase':'Maleta','frisbee':'Frisbee','sports ball':'Pelota',
    'bottle':'Botella','wine glass':'Copa','cup':'Taza/Vaso','fork':'Tenedor',
    'knife':'Cuchillo','spoon':'Cuchara','bowl':'Tazón','banana':'Plátano',
    'apple':'Manzana','sandwich':'Bocadillo','orange':'Naranja','pizza':'Pizza',
    'donut':'Donut','cake':'Tarta','chair':'Silla','couch':'Sofá',
    'potted plant':'Planta','dining table':'Mesa','toilet':'Inodoro','tv':'TV',
    'laptop':'Portátil','mouse':'Ratón','remote':'Mando','keyboard':'Teclado',
    'cell phone':'Móvil','microwave':'Microondas','oven':'Horno',
    'toaster':'Tostadora','sink':'Lavabo','refrigerator':'Nevera','book':'Libro',
    'clock':'Reloj','vase':'Jarrón','scissors':'Tijeras','teddy bear':'Peluche',
    'hair drier':'Secador','toothbrush':'Cepillo dientes',
}

# ─── Estado compartido ────────────────────────────────────────────────────────
class AppState:
    def __init__(self):
        self.lock            = threading.Lock()
        self.hands           = []           # lista de {lm3d, norm_lm, hand}
        self.running         = True
        self.selected_planet = '3'
        self.trail           = deque(maxlen=200)
        self.planet_active   = False
        self.planet_center   = np.zeros(3)
        self.planet_radius   = 0.04
        self.solar_start     = None
        self.detections      = []           # resultados YOLO cacheados
        # Coordenadas pixel del planeta AR (para mostrar en cámara)
        self.ar_cx           = 0
        self.ar_cy           = 0
        self.ar_r            = 0

state = AppState()

# ─── Gestos ───────────────────────────────────────────────────────────────────
def index_raised(nlm):
    return nlm[8].y < nlm[6].y

def finger_raised(nlm, tip, pip):
    return nlm[tip].y < nlm[pip].y

def count_raised(nlm):
    return sum(finger_raised(nlm, t, p) for t, p in [(8,6),(12,10),(16,14),(20,18)])

# ─── Dibujo AR del planeta en la cámara (OpenCV) ─────────────────────────────

def _to_bgr(rgb_tuple):
    r, g, b = rgb_tuple
    return (int(b*255), int(g*255), int(r*255))

def _rings_ar(frame, cx, cy, r, p_info, front: bool):
    """Dibuja la mitad delantera o trasera de los anillos de un planeta."""
    ring_bgr  = _to_bgr(p_info.get('ring_color', (0.8,0.7,0.4)))
    tilt      = p_info.get('ring_tilt', 'flat')
    step      = max(2, r // 7)
    thickness = max(1, r // 15)

    if tilt == 'flat':   # Saturno — anillos horizontales
        b = max(3, r // 5)
        for rr in range(int(r * 1.3), int(r * 2.2), step):
            # front=True → mitad inferior (delante del planeta en perspectiva)
            sa, ea = (0, 180) if front else (180, 360)
            cv2.ellipse(frame, (cx, cy), (rr, b), 0, sa, ea, ring_bgr, thickness, cv2.LINE_AA)
    else:  # Urano — anillos verticales
        a = max(3, r // 5)
        # Para Urano los anillos se muestran completos (siempre visibles lateralmente)
        for rr in range(int(r * 1.3), int(r * 2.2), step):
            cv2.ellipse(frame, (cx, cy), (a, rr), 0, 0, 360, ring_bgr, thickness, cv2.LINE_AA)

def _earth_texture(canvas, cx, cy, r):
    """Continentes verdes y casquetes polares blancos sobre la Tierra."""
    np.random.seed(42)
    for _ in range(9):
        ang  = np.random.uniform(0, 2 * math.pi)
        dist = np.random.uniform(0, r * 0.72)
        px   = int(cx + dist * math.cos(ang))
        py   = int(cy + dist * math.sin(ang))
        ea   = np.random.randint(max(3, r//9), max(6, r//3))
        eb   = np.random.randint(max(2, r//12), max(3, ea))
        arot = int(np.random.uniform(0, 180))
        cv2.ellipse(canvas, (px, py), (ea, eb), arot, 0, 360, (33, 139, 33), -1, cv2.LINE_AA)
    cap_rx = int(r * 0.45);  cap_ry = int(r * 0.22)
    cv2.ellipse(canvas, (cx, cy - int(r*0.80)), (cap_rx, cap_ry), 0, 0, 360, (228,238,255), -1)
    cv2.ellipse(canvas, (cx, cy + int(r*0.80)), (cap_rx, cap_ry), 0, 0, 360, (228,238,255), -1)

def _jupiter_texture(canvas, cx, cy, r, p_info):
    """Bandas horizontales de Júpiter."""
    band_bgr = _to_bgr(p_info.get('band_color', (0.45, 0.28, 0.10)))
    n = 10
    for i in range(n):
        y0 = cy - r + (2 * r * i // n)
        y1 = cy - r + (2 * r * (i + 1) // n)
        if i % 2 == 0:
            cv2.rectangle(canvas, (cx - r, y0), (cx + r, y1), band_bgr, -1)

def _mars_texture(canvas, cx, cy, r):
    np.random.seed(17)
    for _ in range(5):
        ang  = np.random.uniform(0, 2 * math.pi)
        dist = np.random.uniform(0, r * 0.65)
        px   = int(cx + dist * math.cos(ang))
        py   = int(cy + dist * math.sin(ang))
        cr   = np.random.randint(max(2, r//10), max(4, r//5))
        cv2.circle(canvas, (px, py), cr, (25, 30, 110), -1, cv2.LINE_AA)
    cv2.ellipse(canvas, (cx, cy - int(r*0.82)), (int(r*0.35), int(r*0.18)), 0, 0, 360, (228,238,255), -1)

def _mercury_texture(canvas, cx, cy, r):
    np.random.seed(23)
    for _ in range(7):
        ang  = np.random.uniform(0, 2 * math.pi)
        dist = np.random.uniform(0, r * 0.78)
        px   = int(cx + dist * math.cos(ang))
        py   = int(cy + dist * math.sin(ang))
        cr   = np.random.randint(max(1, r//13), max(3, r//6))
        cv2.circle(canvas, (px, py), cr, (75, 75, 75), -1, cv2.LINE_AA)
        cv2.circle(canvas, (px, py), cr, (175, 175, 175), 1, cv2.LINE_AA)

def _sun_glow_ar(frame, cx, cy, r):
    """Halo difuminado alrededor del Sol."""
    glow = np.zeros_like(frame, dtype=np.uint8)
    for i, (rad_f, col) in enumerate([
        (3.0, (0, 60, 220)), (2.4, (0, 120, 255)), (1.8, (0, 190, 255))
    ]):
        cv2.circle(glow, (cx, cy), int(r * rad_f), col, max(1, r // (3 + i)))
    ks = max(r | 1, 15)
    if ks % 2 == 0:
        ks += 1
    glow = cv2.GaussianBlur(glow, (ks, ks), 0)
    cv2.addWeighted(frame, 1.0, glow, 0.60, 0, frame)

def draw_planet_ar(frame, cx: int, cy: int, base_r: int, planet_key: str):
    """
    Renderiza el planeta seleccionado como overlay AR sobre el frame de cámara.
    Usa una máscara circular para mantener la textura dentro del círculo.
    Para Saturno y Urano dibuja los anillos traseros, luego el cuerpo,
    luego los anillos delanteros para dar efecto de profundidad 3D.
    """
    if planet_key == '0':
        return  # En modo sistema solar no se dibuja planeta individual en AR
    r = max(15, min(frame.shape[1] // 3, int(base_r)))
    h_f, w_f = frame.shape[:2]
    if cx + r * 2 < 0 or cx - r * 2 > w_f or cy + r * 2 < 0 or cy - r * 2 > h_f:
        return

    p   = PLANETS[planet_key]
    bgr = _to_bgr(p['color'])

    # 1 ── Anillos traseros (detrás del planeta)
    if p.get('ring'):
        _rings_ar(frame, cx, cy, r, p, front=False)

    # 2 ── Cuerpo del planeta (con máscara circular)
    mask   = np.zeros((h_f, w_f), dtype=np.uint8)
    cv2.circle(mask, (cx, cy), r, 255, -1)
    canvas = frame.copy()

    # Base de color
    cv2.circle(canvas, (cx, cy), r, bgr, -1, cv2.LINE_AA)

    # Texturas específicas
    if   planet_key == '3': _earth_texture(canvas, cx, cy, r)
    elif planet_key == '5': _jupiter_texture(canvas, cx, cy, r, p)
    elif planet_key == '4': _mars_texture(canvas, cx, cy, r)
    elif planet_key == '1': _mercury_texture(canvas, cx, cy, r)

    # Iluminación: brillo (arriba-izquierda) y sombra (abajo-derecha)
    hl_m = np.zeros((h_f, w_f), dtype=np.uint8)
    cv2.circle(hl_m, (cx - r // 3, cy - r // 3), r // 2, 255, -1)
    hl_m = cv2.bitwise_and(mask, hl_m)
    canvas[hl_m > 0] = np.clip(
        canvas[hl_m > 0].astype(np.int16) + 55, 0, 255).astype(np.uint8)

    sh_m = np.zeros((h_f, w_f), dtype=np.uint8)
    cv2.circle(sh_m, (cx + r // 4, cy + r // 4), int(r * 0.80), 255, -1)
    sh_m = cv2.bitwise_and(mask, sh_m)
    canvas[sh_m > 0] = np.clip(
        canvas[sh_m > 0].astype(np.int16) - 38, 0, 255).astype(np.uint8)

    # Aplicar canvas enmascarado al frame
    frame[mask > 0] = canvas[mask > 0]

    # 3 ── Anillos delanteros (encima del planeta)
    if p.get('ring'):
        _rings_ar(frame, cx, cy, r, p, front=True)

    # 4 ── Halo del Sol
    if p.get('glow'):
        _sun_glow_ar(frame, cx, cy, r)

    # 5 ── Etiqueta del planeta
    lbl  = p['name']
    fscl = min(0.80, max(0.40, r / 48.0))
    lbl_y = max(18, cy - r - 10)
    lbl_x = max(2, cx - int(len(lbl) * 5 * fscl * 1.8))
    (tw, th), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, fscl, 2)
    cv2.rectangle(frame, (lbl_x - 3, lbl_y - th - 4), (lbl_x + tw + 3, lbl_y + 2),
                  (20, 20, 20), -1)
    cv2.putText(frame, lbl, (lbl_x, lbl_y),
                cv2.FONT_HERSHEY_SIMPLEX, fscl, (255, 255, 255), 2, cv2.LINE_AA)

# ─── Dibujo de manos y HUD en cámara (OpenCV) ────────────────────────────────

def draw_hand_frame(frame, nlm, color_bgr):
    h, w = frame.shape[:2]
    pts  = [(int(lm.x * w), int(lm.y * h)) for lm in nlm]
    for si, ei in HAND_CONNECTIONS:
        cv2.line(frame, pts[si], pts[ei], color_bgr, 2, cv2.LINE_AA)
    for i, pt in enumerate(pts):
        if   i == 8:  cv2.circle(frame, pt, 8, (0, 240, 240), -1)
        elif i == 4:  cv2.circle(frame, pt, 6, (0, 140, 255), -1)
        else:         cv2.circle(frame, pt, 4, color_bgr, -1)

def draw_interlink_frame(frame, nlm_a, nlm_b):
    h, w = frame.shape[:2]
    for ti, col in zip(FINGER_TIPS, INTERLINK_BGR):
        a  = nlm_a[ti];  b  = nlm_b[ti]
        pa = (int(a.x * w), int(a.y * h))
        pb = (int(b.x * w), int(b.y * h))
        cv2.line(frame, pa, pb, col, 2, cv2.LINE_AA)
        mid = ((pa[0]+pb[0])//2, (pa[1]+pb[1])//2)
        cv2.circle(frame, mid, 5, col, -1)

def draw_hud(frame, selected, n_hands, p_active, yolo_on):
    h, w = frame.shape[:2]
    ov = frame.copy()
    cv2.rectangle(ov, (0, 0), (w, 62), (10, 10, 28), -1)
    cv2.addWeighted(ov, 0.60, frame, 0.40, 0, frame)

    p   = PLANETS[selected]
    col = _to_bgr(p['color'])
    cv2.putText(frame, f"Planeta: {p['name']}", (10, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.90, col, 2, cv2.LINE_AA)

    status = f"{n_hands}/2 manos"
    if p_active:
        status += "  [ PLANETA AR ACTIVO ]"
    det_str = "  | YOLO ON" if yolo_on else "  | YOLO OFF"
    cv2.putText(frame, status + det_str, (w - 380, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.60, (200, 200, 70), 2, cv2.LINE_AA)

    cv2.putText(frame,
                "1:Merc 2:Venus 3:Tierra 4:Marte 5:Jup 6:Sat 7:Urano 8:Nept 9:Sol 0:SistSolar",
                (8, h - 24), cv2.FONT_HERSHEY_SIMPLEX, 0.37, (160, 160, 160), 1, cv2.LINE_AA)
    cv2.putText(frame,
                "Sube AMBOS INDICES (2 manos) → planeta entre dedos  |  Q:salir  C:limpiar",
                (8, h - 8),  cv2.FONT_HERSHEY_SIMPLEX, 0.37, (110, 200, 110), 1, cv2.LINE_AA)

# ─── Detección de objetos (YOLO) ──────────────────────────────────────────────

def run_yolo(frame_bgr, model):
    """Ejecuta YOLOv8 sobre el frame y devuelve lista de detecciones."""
    results = model(frame_bgr, verbose=False, conf=0.38)
    dets = []
    for r in results:
        for box in r.boxes:
            x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
            conf     = float(box.conf[0])
            cls_name = r.names[int(box.cls[0])]
            label_es = COCO_ES.get(cls_name, cls_name.replace('_', ' ').title())
            dets.append({'box': (x1, y1, x2, y2), 'label_es': label_es, 'conf': conf})
    return dets

def hand_near_box(nlm, box, w, h, margin=35):
    """True si la palma (lm[9]) está dentro o cerca de la bounding box."""
    px = int(nlm[9].x * w);  py = int(nlm[9].y * h)
    x1, y1, x2, y2 = box
    return (x1 - margin) < px < (x2 + margin) and (y1 - margin) < py < (y2 + margin)

def draw_detections(frame, detections, hands_data):
    """
    Dibuja las bounding boxes de YOLO.
    Si una mano está cerca del objeto, lo marca como "Sosteniendo".
    """
    h_f, w_f = frame.shape[:2]
    for det in detections:
        x1, y1, x2, y2 = det['box']
        label_es = det['label_es']
        conf     = det['conf']

        # ¿Alguna mano sostiene este objeto?
        holding_idx = None
        for i, hd in enumerate(hands_data):
            if hand_near_box(hd['norm_lm'], det['box'], w_f, h_f):
                holding_idx = i
                break

        if holding_idx is not None:
            box_col   = (0, 80, 255)   # naranja brillante = sosteniendo
            thickness = 3
            # Texto "Sosteniendo" cerca de la muñeca
            wr_lm = hands_data[holding_idx]['norm_lm'][0]
            wx = int(wr_lm.x * w_f);  wy = int(wr_lm.y * h_f)
            ov = frame.copy()
            msg = f"Sosteniendo: {label_es}"
            (tw, th), _ = cv2.getTextSize(msg, cv2.FONT_HERSHEY_SIMPLEX, 0.75, 2)
            cv2.rectangle(ov, (wx - 5, wy - th - 36), (wx + tw + 5, wy - 20), (0, 40, 180), -1)
            cv2.addWeighted(ov, 0.7, frame, 0.3, 0, frame)
            cv2.putText(frame, msg, (wx, wy - 26),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 220, 255), 2, cv2.LINE_AA)
        else:
            box_col   = (0, 210, 70)   # verde = detectado, no sostenido
            thickness = 2

        # Bounding box
        cv2.rectangle(frame, (x1, y1), (x2, y2), box_col, thickness, cv2.LINE_AA)

        # Etiqueta con fondo
        lbl_str = f"{label_es} {conf:.0%}"
        (tw, th), _ = cv2.getTextSize(lbl_str, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        cv2.rectangle(frame, (x1, y1 - th - 6), (x1 + tw + 4, y1), box_col, -1)
        cv2.putText(frame, lbl_str, (x1 + 2, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)

# ─── Funciones de visualización 3D (Matplotlib) ───────────────────────────────

def sphere_mesh(cx, cy, cz, r, nu=22, nv=14):
    u = np.linspace(0, 2*math.pi, nu)
    v = np.linspace(0, math.pi, nv)
    x = cx + r * np.outer(np.cos(u), np.sin(v))
    y = cy + r * np.outer(np.sin(u), np.sin(v))
    z = cz + r * np.outer(np.ones(nu), np.cos(v))
    return x, y, z

def draw_sphere_3d(ax, cx, cy, cz, r, color, alpha=0.88, fast=False):
    nu, nv = (14, 10) if fast else (22, 14)
    x, y, z = sphere_mesh(cx, cy, cz, r, nu, nv)
    ax.plot_surface(x, y, z, color=color, alpha=alpha, linewidth=0, antialiased=True)

def draw_ring_3d(ax, cx, cy, cz, inner_r, outer_r, color, tilt='flat', alpha=0.50):
    theta = np.linspace(0, 2*math.pi, 60)
    for rr in np.linspace(inner_r, outer_r, 10):
        if tilt == 'flat':
            rx = cx + rr * np.cos(theta);  ry = cy + rr * np.sin(theta)
            rz = np.full_like(theta, cz)
        else:
            rx = np.full_like(theta, cx)
            ry = cy + rr * np.cos(theta);  rz = cz + rr * np.sin(theta)
        ax.plot(rx, ry, rz, color=color, alpha=alpha, linewidth=0.8)

def draw_planet_3d(ax, planet_key, cx, cy, cz, base_r, fast=False):
    if planet_key == '0':
        return
    p = PLANETS[planet_key]
    r = base_r * p['rel_size']
    draw_sphere_3d(ax, cx, cy, cz, r, p['color'], alpha=0.92, fast=fast)
    if p.get('ring'):
        draw_ring_3d(ax, cx, cy, cz, r*1.3, r*2.0,
                     p.get('ring_color', (0.8,0.7,0.4)),
                     tilt=p.get('ring_tilt','flat'))
    ax.text(cx, cy, cz + r*1.5, p['name'],
            color='white', fontsize=7, ha='center', fontweight='bold')

def draw_solar_system_3d(ax, elapsed):
    ax.set_xlim(-1.05, 1.05);  ax.set_ylim(-1.05, 1.05);  ax.set_zlim(-0.30, 0.30)
    for b in SOLAR_BODIES:
        ang = math.radians(b['speed'] * elapsed)
        bx  = b['orbit'] * math.cos(ang)
        by  = b['orbit'] * math.sin(ang)
        if b['orbit'] > 0:
            t = np.linspace(0, 2*math.pi, 80)
            ax.plot(b['orbit']*np.cos(t), b['orbit']*np.sin(t), np.zeros(80),
                    color='#1a2a44', linewidth=0.6, alpha=0.8)
        draw_sphere_3d(ax, bx, by, 0, b['r'], b['color'], fast=True)
        if b.get('ring'):
            draw_ring_3d(ax, bx, by, 0, b['r']*1.3, b['r']*1.9,
                         b.get('ring_color',(0.8,0.7,0.4)), b.get('ring_tilt','flat'), 0.5)
        ax.text(bx, by, b['r']*1.8, b['name'], color='white', fontsize=6, ha='center')

def draw_hand_3d(ax, lm3d, color='cyan'):
    ax.scatter(lm3d[:,0], lm3d[:,1], lm3d[:,2], c=color, s=12, zorder=5, depthshade=True)
    ax.scatter(*lm3d[8], c='yellow', s=65, zorder=6, depthshade=False)
    for si, ei in HAND_CONNECTIONS:
        s = lm3d[si];  e = lm3d[ei]
        ax.plot([s[0],e[0]], [s[1],e[1]], [s[2],e[2]],
                color=color, alpha=0.45, linewidth=1.0)

def draw_interlink_3d(ax, lm_a, lm_b):
    for ti, col in zip(FINGER_TIPS, INTERLINK_MPL):
        a = lm_a[ti];  b = lm_b[ti]
        ax.plot([a[0],b[0]], [a[1],b[1]], [a[2],b[2]],
                color=col, linewidth=2.5, alpha=0.90, zorder=8)
        ax.scatter(*(a+b)/2, c=[col], s=26, zorder=9, depthshade=False)

def draw_cube_ref(ax, size=0.10):
    s = size
    corners = np.array([
        [-s,-s,-s],[+s,-s,-s],[+s,+s,-s],[-s,+s,-s],
        [-s,-s,+s],[+s,-s,+s],[+s,+s,+s],[-s,+s,+s],
    ])
    fi = [[0,1,2,3],[4,5,6,7],[0,1,5,4],[2,3,7,6],[0,3,7,4],[1,2,6,5]]
    ax.add_collection3d(Poly3DCollection(
        [[corners[j] for j in f] for f in fi],
        alpha=0.05, facecolor='cyan', edgecolor='#1a3333', linewidth=0.7))

# ─── Hilo de cámara ───────────────────────────────────────────────────────────

def camera_thread(camera_index: int, yolo_model):
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        print("[ERROR] No se pudo abrir la cámara.")
        state.running = False
        return

    base_opts = mp_python.BaseOptions(model_asset_path=MODEL_FILENAME)
    opts = mp_vision.HandLandmarkerOptions(
        base_options=base_opts,
        running_mode=mp_vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.65,
        min_hand_presence_confidence=0.50,
        min_tracking_confidence=0.50,
    )

    t0          = time.monotonic()
    frame_count = 0
    cached_dets = []

    with mp_vision.HandLandmarker.create_from_options(opts) as lmker:
        while state.running:
            ok, frame = cap.read()
            if not ok:
                continue
            frame       = cv2.flip(frame, 1)
            h_f, w_f    = frame.shape[:2]
            ts_ms       = int((time.monotonic() - t0) * 1000)
            frame_count += 1

            # ── MediaPipe: detección de manos ────────────────────────────────
            rgb    = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            det    = lmker.detect_for_video(mp_img, ts_ms)

            hands_data = []
            if det.hand_landmarks and det.hand_world_landmarks:
                for i, (nlm, wlm) in enumerate(
                        zip(det.hand_landmarks, det.hand_world_landmarks)):
                    lm3d = np.array([[l.x, l.y, l.z] for l in wlm], dtype=np.float32)
                    label = 'Mano'
                    if det.handedness and i < len(det.handedness) and det.handedness[i]:
                        label = det.handedness[i][0].display_name
                    hands_data.append({'lm3d': lm3d, 'norm_lm': nlm, 'hand': label})

            # ── YOLO: cada 4 frames ──────────────────────────────────────────
            if yolo_model is not None and frame_count % 4 == 0:
                cached_dets = run_yolo(frame, yolo_model)

            # ── Estado del planeta (AR) ──────────────────────────────────────
            p_active = False
            ar_cx = ar_cy = 0;  ar_r = 0
            p3d_center = np.zeros(3);  p3d_radius = 0.04

            if len(hands_data) == 2:
                h0, h1 = hands_data
                if index_raised(h0['norm_lm']) and index_raised(h1['norm_lm']):
                    # Coordenadas píxel de las puntas de los índices
                    ix0 = int(h0['norm_lm'][8].x * w_f);  iy0 = int(h0['norm_lm'][8].y * h_f)
                    ix1 = int(h1['norm_lm'][8].x * w_f);  iy1 = int(h1['norm_lm'][8].y * h_f)
                    ar_cx = (ix0 + ix1) // 2
                    ar_cy = (iy0 + iy1) // 2
                    dist_px = math.hypot(ix1 - ix0, iy1 - iy0)
                    ar_r    = int(np.clip(dist_px / 2.2, 15, w_f // 3))
                    # Coordenadas 3D del mundo para el matplotlib
                    t0_w = h0['lm3d'][8];  t1_w = h1['lm3d'][8]
                    p3d_center = (t0_w + t1_w) / 2
                    p3d_radius = float(np.clip(np.linalg.norm(t1_w - t0_w) / 2.5, 0.008, 0.065))
                    p_active   = True

            # ── Actualizar estado compartido ─────────────────────────────────
            with state.lock:
                state.hands         = hands_data
                state.planet_active = p_active
                state.planet_center = p3d_center
                state.planet_radius = p3d_radius
                state.ar_cx         = ar_cx
                state.ar_cy         = ar_cy
                state.ar_r          = ar_r
                state.detections    = cached_dets
                if len(hands_data) == 1 and index_raised(hands_data[0]['norm_lm']):
                    state.trail.append(hands_data[0]['lm3d'][8].copy())
                selected = state.selected_planet

            # ── Renderizar frame ─────────────────────────────────────────────
            # 1. Detecciones YOLO (debajo de todo lo demás)
            draw_detections(frame, cached_dets, hands_data)

            # 2. Líneas de entrelazado entre dedos (2 manos)
            if len(hands_data) == 2:
                draw_interlink_frame(frame, hands_data[0]['norm_lm'], hands_data[1]['norm_lm'])

            # 3. Esqueletos de manos
            for i, hd in enumerate(hands_data):
                draw_hand_frame(frame, hd['norm_lm'], HAND_COLORS_BGR[i % 2])
                wr = hd['norm_lm'][0]
                cv2.putText(frame, hd['hand'],
                            (int(wr.x*w_f)-20, int(wr.y*h_f)+24),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.60,
                            HAND_COLORS_BGR[i % 2], 2, cv2.LINE_AA)

            # 4. Planeta AR encima de las manos
            if p_active:
                draw_planet_ar(frame, ar_cx, ar_cy, ar_r, selected)

            # 5. HUD
            draw_hud(frame, selected, len(hands_data), p_active, yolo_model is not None)

            cv2.imshow("Camara AR — Manos + Planetas + Objetos", frame)
            key = cv2.waitKey(1) & 0xFF

            if key in (ord('q'), ord('Q'), 27):
                state.running = False;  break
            elif key in (ord('c'), ord('C')):
                with state.lock:
                    state.trail.clear()
            elif 48 <= key <= 57:
                k = chr(key)
                with state.lock:
                    state.selected_planet = k
                    state.solar_start = time.monotonic() if k == '0' else None

    cap.release()
    cv2.destroyAllWindows()

# ─── Visualización 3D (hilo principal) ───────────────────────────────────────

def run_visualization():
    plt.ion()
    fig = plt.figure(figsize=(11, 8), facecolor='#07071a')
    fig.canvas.manager.set_window_title("3D — Esqueleto + Sistema Solar")
    ax  = fig.add_subplot(111, projection='3d')

    def on_key(ev):
        if ev.key in ('q', 'escape'):
            state.running = False
        elif ev.key in ('c',):
            with state.lock:
                state.trail.clear()
        elif ev.key in PLANETS:
            with state.lock:
                state.selected_planet = ev.key
                state.solar_start = time.monotonic() if ev.key == '0' else None

    fig.canvas.mpl_connect('key_press_event', on_key)
    fig.canvas.mpl_connect('close_event', lambda _: setattr(state, 'running', False))

    while state.running:
        ax.cla()
        ax.set_facecolor('#07071a')
        for pane in [ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane]:
            pane.fill = False;  pane.set_edgecolor('#101035')
        ax.tick_params(colors='#444466', labelsize=6)
        ax.set_xlabel('X', color='#6666aa', fontsize=8)
        ax.set_ylabel('Y', color='#6666aa', fontsize=8)
        ax.set_zlabel('Z', color='#6666aa', fontsize=8)

        with state.lock:
            hands      = list(state.hands)
            trail      = list(state.trail)
            p_active   = state.planet_active
            p_center   = state.planet_center.copy()
            p_radius   = state.planet_radius
            planet_key = state.selected_planet
            sol_start  = state.solar_start

        solar_mode = (planet_key == '0' and sol_start is not None)

        # ── Modo Sistema Solar animado ───────────────────────────────────────
        if solar_mode:
            draw_solar_system_3d(ax, time.monotonic() - sol_start)
            for i, hd in enumerate(hands):
                draw_hand_3d(ax, hd['lm3d'] * 2.0, ['cyan','#4488ff'][i%2])
            if len(hands) == 2:
                draw_interlink_3d(ax, hands[0]['lm3d']*2.0, hands[1]['lm3d']*2.0)
            ax.set_title("Sistema Solar  —  0=volver · 1-9=planeta · Q=salir",
                         color='white', fontsize=10, pad=8)

        # ── Modo planeta individual ──────────────────────────────────────────
        else:
            ax.set_xlim(-0.30, 0.30);  ax.set_ylim(-0.30, 0.30);  ax.set_zlim(-0.30, 0.30)
            if not p_active:
                draw_cube_ref(ax, 0.10)

            for i, hd in enumerate(hands):
                draw_hand_3d(ax, hd['lm3d'], ['cyan','#4488ff'][i%2])
            if len(hands) == 2:
                draw_interlink_3d(ax, hands[0]['lm3d'], hands[1]['lm3d'])

            if len(trail) >= 2:
                ta = np.array(trail)
                for i in range(len(ta)-1):
                    t = i / max(len(ta)-1, 1)
                    ax.plot(ta[i:i+2,0], ta[i:i+2,1], ta[i:i+2,2],
                            color=(1.0, t*0.8+0.2, 0.0), linewidth=2.0, alpha=0.82)

            # Planeta en 3D (refleja el AR de la cámara)
            if p_active:
                draw_planet_3d(ax, planet_key, *p_center, p_radius)

            pname    = PLANETS[planet_key]['name']
            n_hands  = len(hands)
            mode_str = ("PLANETA AR ACTIVO" if p_active else
                        "Dibujando rastro" if (n_hands==1 and len(trail)>0) else
                        "Mueve tus manos")
            ax.set_title(
                f"[{pname}]  {n_hands}/2 manos  —  {mode_str}\n"
                "1-9:planeta · 0:SistSolar · C:limpiar · Q:salir",
                color='white', fontsize=10, pad=8)

        plt.draw()
        plt.pause(0.025)

    plt.close('all')

# ─── Punto de entrada ─────────────────────────────────────────────────────────

def main():
    print("=" * 68)
    print("  Hand Tracking AR — Planetas + Detección de Objetos + 2 Manos")
    print("=" * 68)
    ensure_model()

    yolo_model = None
    if YOLO_AVAILABLE:
        print("[INFO] Cargando YOLOv8n (primera vez descarga ~6 MB)...")
        yolo_model = _YOLO('yolov8n.pt')
        print("[INFO] YOLO listo.")
    else:
        print("[WARN] YOLO desactivado.  pip install ultralytics  para activarlo.")

    print("  Planeta por defecto: Tierra (tecla 3)")
    print("  Sube AMBOS ÍNDICES para crear el planeta AR entre tus manos")
    print("  Agarra un objeto → YOLO lo identifica en español")
    print("=" * 68)

    cam = threading.Thread(target=camera_thread, args=(0, yolo_model), daemon=True)
    cam.start()
    run_visualization()   # hilo principal — requerido por Matplotlib

    state.running = False
    cam.join(timeout=3.0)
    print("[INFO] Programa terminado.")


if __name__ == "__main__":
    main()
