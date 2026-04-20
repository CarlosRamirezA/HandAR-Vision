"""
generate_diagrams.py
Genera los diagramas de arquitectura del proyecto HandAR Vision
y los guarda como PNG en la carpeta docs/

Uso:
    python generate_diagrams.py
"""

import matplotlib
matplotlib.use('Agg')   # renderizado sin pantalla
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.patheffects as pe
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, ArrowStyle
import numpy as np
import os

os.makedirs('docs', exist_ok=True)

# ─── Paleta de colores ────────────────────────────────────────────────────────
BG       = '#0a0a1f'
C_BLUE   = '#1a6fde'
C_GREEN  = '#1db954'
C_ORANGE = '#ff7c00'
C_PURPLE = '#9b59b6'
C_CYAN   = '#00c8c8'
C_RED    = '#e74c3c'
C_YELLOW = '#f1c40f'
C_GREY   = '#5d6d7e'
WHITE    = '#f0f0f0'

def styled_box(ax, x, y, w, h, label, color, fontsize=9, sublabel='', alpha=0.92):
    """Dibuja una caja redondeada con texto."""
    box = FancyBboxPatch((x - w/2, y - h/2), w, h,
                         boxstyle='round,pad=0.05',
                         facecolor=color, edgecolor='white',
                         linewidth=1.2, alpha=alpha, zorder=3)
    ax.add_patch(box)
    ax.text(x, y + (0.06 if sublabel else 0), label,
            ha='center', va='center', color='white',
            fontsize=fontsize, fontweight='bold', zorder=4)
    if sublabel:
        ax.text(x, y - 0.11, sublabel, ha='center', va='center',
                color='#cccccc', fontsize=fontsize - 2, zorder=4, style='italic')

def arrow(ax, x0, y0, x1, y1, color=WHITE, lw=1.5, style='->', label=''):
    ax.annotate('', xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle=style, color=color,
                                lw=lw, connectionstyle='arc3,rad=0.0'),
                zorder=5)
    if label:
        mx, my = (x0+x1)/2, (y0+y1)/2
        ax.text(mx+0.02, my+0.02, label, color='#aaaaaa', fontsize=7, zorder=6)


# ═══════════════════════════════════════════════════════════════════════════════
#  DIAGRAMA 1 — Arquitectura general del sistema
# ═══════════════════════════════════════════════════════════════════════════════
def diagram_system_overview():
    fig, ax = plt.subplots(figsize=(14, 9))
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)
    ax.set_xlim(0, 14);  ax.set_ylim(0, 9)
    ax.axis('off')
    ax.set_title('HandAR Vision — System Architecture',
                 color=WHITE, fontsize=16, fontweight='bold', pad=14)

    # ── Cámara ───────────────────────────────────────────────────────────────
    styled_box(ax, 2.0, 7.0, 2.4, 0.8, '📷 Webcam', C_GREY, sublabel='OpenCV VideoCapture')

    # ── Thread B ─────────────────────────────────────────────────────────────
    cam_box = FancyBboxPatch((3.8, 4.2), 6.4, 3.4,
                             boxstyle='round,pad=0.1',
                             facecolor='#111133', edgecolor=C_BLUE,
                             linewidth=2, alpha=0.5, zorder=2)
    ax.add_patch(cam_box)
    ax.text(7.0, 7.55, 'Thread B  (Daemon)',
            ha='center', color=C_BLUE, fontsize=10, fontweight='bold', zorder=4)

    styled_box(ax, 5.5, 6.6, 2.6, 0.8, '🤚 MediaPipe', C_GREEN,
               sublabel='HandLandmarker Tasks API')
    styled_box(ax, 8.5, 6.6, 2.6, 0.8, '🔍 YOLOv8n', C_RED,
               sublabel='80 COCO classes ÷4 frames')
    styled_box(ax, 5.5, 5.5, 2.6, 0.7, '21 Landmarks × 2', C_GREEN,
               sublabel='world 3D (meters)')
    styled_box(ax, 8.5, 5.5, 2.6, 0.7, 'Bounding Boxes', C_RED,
               sublabel='label_es + conf')
    styled_box(ax, 7.0, 4.55, 3.6, 0.7, '🎨 AR Overlay (OpenCV)', C_ORANGE,
               sublabel='Planet + YOLO + HUD + Hands')

    # ── AppState ──────────────────────────────────────────────────────────────
    styled_box(ax, 7.0, 3.2, 4.0, 0.8, '🔒 AppState (threading.Lock)', C_PURPLE,
               sublabel='hands / trail / planet / detections')

    # ── Thread A ──────────────────────────────────────────────────────────────
    th_box = FancyBboxPatch((9.6, 1.0), 4.0, 1.8,
                            boxstyle='round,pad=0.1',
                            facecolor='#111133', edgecolor=C_CYAN,
                            linewidth=2, alpha=0.5, zorder=2)
    ax.add_patch(th_box)
    ax.text(11.6, 2.75, 'Thread A  (Main)',
            ha='center', color=C_CYAN, fontsize=10, fontweight='bold', zorder=4)
    styled_box(ax, 11.6, 1.9, 3.2, 0.8, '🌌 Matplotlib 3D', C_CYAN,
               sublabel='Skeleton + Solar System + Trail')

    # ── Salidas ───────────────────────────────────────────────────────────────
    styled_box(ax, 3.2, 1.9, 3.0, 0.8, '🖥️ Camera Window', C_ORANGE,
               sublabel='AR + YOLO + HUD')
    styled_box(ax, 7.0, 1.9, 2.2, 0.8, 'Gesture\nEngine', C_PURPLE, fontsize=8)

    # ── Flechas ───────────────────────────────────────────────────────────────
    arrow(ax, 3.2, 7.0, 3.9, 7.0)                         # cam → thread B
    arrow(ax, 5.5, 7.0, 5.5, 7.0)                         # (already inside)
    arrow(ax, 4.8, 6.6, 4.22, 6.6, label='RGB frames')    # cam → mediapipe
    arrow(ax, 7.8, 6.6, 7.22, 6.6)                        # shared frame
    arrow(ax, 5.5, 6.2, 5.5, 5.85)
    arrow(ax, 8.5, 6.2, 8.5, 5.85)
    arrow(ax, 5.5, 5.15, 5.5, 4.9)
    arrow(ax, 8.5, 5.15, 8.5, 4.9)
    arrow(ax, 7.0, 4.2, 7.0, 3.6)
    arrow(ax, 7.0, 2.8, 7.0, 2.3)
    arrow(ax, 6.0, 2.8, 3.8, 2.3, color=C_ORANGE)
    arrow(ax, 8.0, 2.8, 9.7, 2.3, color=C_CYAN)

    # ── Leyenda ───────────────────────────────────────────────────────────────
    legend_items = [
        mpatches.Patch(color=C_GREEN,  label='MediaPipe (TFLite)'),
        mpatches.Patch(color=C_RED,    label='YOLOv8n (PyTorch)'),
        mpatches.Patch(color=C_ORANGE, label='AR Rendering (OpenCV)'),
        mpatches.Patch(color=C_CYAN,   label='3D Viz (Matplotlib)'),
        mpatches.Patch(color=C_PURPLE, label='Shared State / Gesture'),
    ]
    ax.legend(handles=legend_items, loc='lower left',
              framealpha=0.3, labelcolor='white', fontsize=8,
              facecolor=BG, edgecolor='#444466')

    plt.tight_layout()
    plt.savefig('docs/architecture_overview.png', dpi=150, bbox_inches='tight',
                facecolor=BG)
    plt.close()
    print('[OK] docs/architecture_overview.png')


# ═══════════════════════════════════════════════════════════════════════════════
#  DIAGRAMA 2 — Pipeline de Deep Learning
# ═══════════════════════════════════════════════════════════════════════════════
def diagram_dl_pipeline():
    fig, axes = plt.subplots(1, 2, figsize=(16, 9))
    fig.patch.set_facecolor(BG)
    fig.suptitle('Deep Learning Pipelines', color=WHITE, fontsize=16,
                 fontweight='bold', y=0.97)

    # ── Sub-1: MediaPipe Hand Landmark ────────────────────────────────────────
    ax = axes[0]
    ax.set_facecolor(BG);  ax.set_xlim(0, 6);  ax.set_ylim(0, 10)
    ax.axis('off')
    ax.set_title('MediaPipe HandLandmarker', color=C_GREEN, fontsize=12, pad=8)

    steps_mp = [
        (3, 9.2, 'Raw Frame\n(BGR 1280×720)', C_GREY, ''),
        (3, 7.9, 'cv2.flip() + cvtColor\nBGR → RGB', C_GREY, ''),
        (3, 6.6, 'mp.Image (SRGB)\n+ timestamp_ms', C_BLUE, ''),
        (3, 5.3, 'BlazePalm Detector\n(hand bounding box)', C_GREEN, 'CNN — ~3M params'),
        (3, 4.0, 'Hand Landmark Model\n(21 keypoints)', C_GREEN, 'CNN — ~3.4M params'),
        (1.4, 2.6, 'NormalizedLandmark\n× 21  [x,y ∈ 0–1]', C_CYAN, 'image coords'),
        (4.6, 2.6, 'World Landmark\n× 21  [x,y,z m]', C_ORANGE, 'metric 3D'),
        (1.4, 1.3, 'AR Pixel\nCoords', C_ORANGE, 'used in OpenCV'),
        (4.6, 1.3, '3D Skeleton\nMatplotlib', C_CYAN, 'used in 3D view'),
    ]
    for x, y, lbl, col, sub in steps_mp:
        styled_box(ax, x, y, 2.6, 0.7, lbl, col, fontsize=8, sublabel=sub)

    for y0, y1 in [(8.85, 8.25), (7.55, 6.95), (6.25, 5.65),
                   (4.95, 4.35)]:
        arrow(ax, 3, y0, 3, y1)
    arrow(ax, 3, 3.65, 1.4, 2.95)
    arrow(ax, 3, 3.65, 4.6, 2.95)
    arrow(ax, 1.4, 2.25, 1.4, 1.65)
    arrow(ax, 4.6, 2.25, 4.6, 1.65)

    # ── Sub-2: YOLOv8n Object Detection ───────────────────────────────────────
    ax = axes[1]
    ax.set_facecolor(BG);  ax.set_xlim(0, 6);  ax.set_ylim(0, 10)
    ax.axis('off')
    ax.set_title('YOLOv8n Object Detection', color=C_RED, fontsize=12, pad=8)

    steps_yolo = [
        (3, 9.2, 'Raw Frame (BGR)', C_GREY, ''),
        (3, 7.9, 'Every 4 frames\n(~10 fps effective)', C_GREY, 'performance trade-off'),
        (3, 6.5, 'CSPDarknet Backbone\nFeature extraction', C_RED, '3.2M parameters'),
        (3, 5.2, 'PANet Neck\nMulti-scale fusion', C_RED, '(P3, P4, P5)'),
        (3, 3.9, 'Decoupled Head\nClass + BBox regression', C_RED, '80 COCO classes'),
        (3, 2.7, 'NMS  (conf ≥ 0.38)\nFiltered detections', C_ORANGE, ''),
        (1.4, 1.5, 'BBox xyxy\n+ confidence', C_CYAN, ''),
        (4.6, 1.5, 'Class → Spanish\nlabel', C_ORANGE, 'COCO_ES dict'),
    ]
    for x, y, lbl, col, sub in steps_yolo:
        styled_box(ax, x, y, 2.6, 0.7, lbl, col, fontsize=8, sublabel=sub)

    for y0, y1 in [(8.85, 8.25), (7.55, 6.85), (6.15, 5.55),
                   (4.85, 4.25), (3.55, 3.05)]:
        arrow(ax, 3, y0, 3, y1)
    arrow(ax, 3, 2.35, 1.4, 1.85)
    arrow(ax, 3, 2.35, 4.6, 1.85)

    # Etiqueta de precisión
    ax.text(5.5, 4.5, 'mAP50\n37.3%', color=C_YELLOW, fontsize=9,
            fontweight='bold', ha='center',
            bbox=dict(boxstyle='round', facecolor='#222244', edgecolor=C_YELLOW, alpha=0.8))

    plt.tight_layout()
    plt.savefig('docs/deep_learning_pipeline.png', dpi=150, bbox_inches='tight',
                facecolor=BG)
    plt.close()
    print('[OK] docs/deep_learning_pipeline.png')


# ═══════════════════════════════════════════════════════════════════════════════
#  DIAGRAMA 3 — AR Rendering Pipeline
# ═══════════════════════════════════════════════════════════════════════════════
def diagram_ar_pipeline():
    fig, ax = plt.subplots(figsize=(14, 7))
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)
    ax.set_xlim(0, 14);  ax.set_ylim(0, 7)
    ax.axis('off')
    ax.set_title('AR Rendering Pipeline  (OpenCV Frame Layers)',
                 color=WHITE, fontsize=14, fontweight='bold', pad=12)

    # Capas del pipeline de renderizado (izquierda → derecha)
    layers = [
        (1.2,  3.5, 'Raw\nFrame', C_GREY,   ''),
        (3.0,  3.5, 'YOLO\nBoxes', C_RED,   'Layer 1'),
        (5.0,  3.5, 'Interlink\nLines', C_CYAN, 'Layer 2\n(rainbow)'),
        (7.0,  3.5, 'Hand\nSkeletons', C_GREEN, 'Layer 3'),
        (9.0,  3.5, 'Planet AR\nOverlay', C_ORANGE, 'Layer 4'),
        (11.0, 3.5, 'HUD\n(semi-transparent)', C_PURPLE, 'Layer 5'),
        (13.0, 3.5, 'Final\nFrame', WHITE, ''),
    ]
    for x, y, lbl, col, sub in layers:
        w = 1.4 if lbl != 'Final\nFrame' else 1.4
        styled_box(ax, x, y, w, 1.0, lbl, col, fontsize=9, sublabel=sub)
        if x < 13.0:
            arrow(ax, x + 0.7, y, x + 1.45, y, lw=2)

    # Detalles del Planet AR
    planet_details = [
        (9.0, 5.8, 'Pass 1: Ring back arcs (180°–360°)', C_ORANGE),
        (9.0, 5.15, 'Pass 2: Circular mask + base color', C_ORANGE),
        (9.0, 4.5,  'Pass 3: Planet texture (Earth/Jupiter…)', C_ORANGE),
        (9.0, 3.85, 'Pass 4: Highlight (top-left) + Shadow', C_ORANGE),
        (9.0, 3.2,  'Pass 5: Ring front arcs (0°–180°)', C_ORANGE),
        (9.0, 2.55, 'Pass 6: Sun glow (GaussianBlur layers)', C_YELLOW),
    ]
    for x, y, lbl, col in planet_details:
        ax.text(x, y, lbl, ha='center', va='center', color=col,
                fontsize=7.5, zorder=4,
                bbox=dict(boxstyle='round,pad=0.2', facecolor='#151530',
                          edgecolor=col, alpha=0.8))
    # Línea conectora
    ax.plot([9.0, 9.0], [5.95, 5.0], color=C_ORANGE, lw=1.5, linestyle='--', zorder=3)
    ax.plot([9.0, 9.0], [5.0, 4.0 + 0.5], color=C_ORANGE, lw=1.5, linestyle='--', zorder=3)

    # Nota sobre iluminación AR
    ax.text(9.0, 1.7,
            '3D depth illusion: rings rendered in 2 passes (back → planet → front)',
            ha='center', color='#aaaaaa', fontsize=8, style='italic')

    plt.tight_layout()
    plt.savefig('docs/ar_rendering_pipeline.png', dpi=150, bbox_inches='tight',
                facecolor=BG)
    plt.close()
    print('[OK] docs/ar_rendering_pipeline.png')


# ═══════════════════════════════════════════════════════════════════════════════
#  DIAGRAMA 4 — Hand landmarks map
# ═══════════════════════════════════════════════════════════════════════════════
def diagram_hand_landmarks():
    fig, ax = plt.subplots(figsize=(10, 9))
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)
    ax.set_xlim(-1, 6);  ax.set_ylim(-0.5, 9)
    ax.axis('off')
    ax.set_title('MediaPipe — 21 Hand Landmarks',
                 color=WHITE, fontsize=14, fontweight='bold', pad=12)

    # Posiciones aproximadas de los 21 landmarks (x, y)
    LM = {
        0:  (2.5, 0.5),   # WRIST
        1:  (1.7, 1.5),   2:  (1.3, 2.4),   3:  (1.0, 3.2),   4:  (0.7, 4.0),  # thumb
        5:  (2.0, 2.7),   6:  (2.0, 3.7),   7:  (2.0, 4.5),   8:  (2.0, 5.3),  # index
        9:  (2.5, 2.6),   10: (2.5, 3.7),   11: (2.5, 4.6),   12: (2.5, 5.5),  # middle
        13: (3.0, 2.6),   14: (3.0, 3.6),   15: (3.0, 4.4),   16: (3.0, 5.2),  # ring
        17: (3.5, 2.3),   18: (3.8, 3.2),   19: (3.8, 4.0),   20: (3.8, 4.7),  # pinky
    }

    CONNECTIONS = [
        (0,1),(1,2),(2,3),(3,4),
        (0,5),(5,6),(6,7),(7,8),
        (5,9),(9,10),(10,11),(11,12),
        (9,13),(13,14),(14,15),(15,16),
        (13,17),(17,18),(18,19),(19,20),
        (0,17),
    ]

    FINGER_COLORS = {
        (0,1,2,3,4):      '#e74c3c',   # pulgar - rojo
        (5,6,7,8):        '#ff7c00',   # índice - naranja
        (9,10,11,12):     '#f1c40f',   # medio - amarillo
        (13,14,15,16):    '#2ecc71',   # anular - verde
        (17,18,19,20):    '#3498db',   # meñique - azul
    }
    lm_color = {}
    for group, col in FINGER_COLORS.items():
        for i in group:
            lm_color[i] = col
    lm_color[0] = WHITE  # muñeca

    # Conexiones
    for si, ei in CONNECTIONS:
        x0, y0 = LM[si];  x1, y1 = LM[ei]
        ax.plot([x0, x1], [y0, y1], color='#445566', lw=2.5, zorder=2)

    # Puntos y etiquetas
    for i, (x, y) in LM.items():
        col = lm_color.get(i, WHITE)
        ax.scatter(x, y, s=220, color=col, zorder=4, edgecolors='white', linewidths=0.8)
        ax.text(x + 0.18, y + 0.05, str(i), color='white',
                fontsize=8, fontweight='bold', zorder=5)

    # Etiquetas de dedos
    finger_labels = [
        (0.4, 3.8, 'Pulgar\n(Thumb)', '#e74c3c'),
        (1.55, 5.6, 'Índice\n(Index)', '#ff7c00'),
        (2.5, 5.85, 'Medio\n(Middle)', '#f1c40f'),
        (3.45, 5.5, 'Anular\n(Ring)', '#2ecc71'),
        (4.3, 4.7, 'Meñique\n(Pinky)', '#3498db'),
        (2.5, 0.1, 'Muñeca (Wrist = 0)', WHITE),
    ]
    for x, y, lbl, col in finger_labels:
        ax.text(x, y, lbl, color=col, fontsize=9, ha='center',
                fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.3', facecolor=BG,
                          edgecolor=col, alpha=0.85))

    # Leyenda de gestos
    ax.text(5.2, 8.5, 'Gesture detection', color=WHITE, fontsize=10,
            fontweight='bold', ha='center')
    gestures = [
        'Index raised:\nlm[8].y < lm[6].y',
        'Count fingers:\ncheck 4 tip-pip pairs',
        'Both indexes up:\nplanet AR activated',
    ]
    for j, g in enumerate(gestures):
        ax.text(5.2, 7.4 - j * 1.1, g, color='#aaaadd', fontsize=8,
                ha='center',
                bbox=dict(boxstyle='round,pad=0.4', facecolor='#151535',
                          edgecolor='#334466', alpha=0.9))

    plt.tight_layout()
    plt.savefig('docs/hand_landmarks.png', dpi=150, bbox_inches='tight',
                facecolor=BG)
    plt.close()
    print('[OK] docs/hand_landmarks.png')


# ═══════════════════════════════════════════════════════════════════════════════
#  DIAGRAMA 5 — Threading model
# ═══════════════════════════════════════════════════════════════════════════════
def diagram_threading():
    fig, ax = plt.subplots(figsize=(13, 6))
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)
    ax.set_xlim(0, 13);  ax.set_ylim(0, 6)
    ax.axis('off')
    ax.set_title('Threading Model — Concurrent Execution',
                 color=WHITE, fontsize=14, fontweight='bold', pad=12)

    # Thread A (Main)
    ta = FancyBboxPatch((0.3, 0.4), 5.5, 5.0, boxstyle='round,pad=0.1',
                        facecolor='#0a1a3a', edgecolor=C_CYAN, lw=2, alpha=0.7)
    ax.add_patch(ta)
    ax.text(3.05, 5.2, 'Thread A  (Main / Matplotlib)',
            ha='center', color=C_CYAN, fontsize=11, fontweight='bold')

    ta_steps = [
        (3.05, 4.3, 'plt.ion()\nMatplotlib interactive mode', C_CYAN),
        (3.05, 3.3, 'while state.running:\n  ax.cla() + redraw', C_CYAN),
        (3.05, 2.3, '3D Skeleton\n+ Solar System\n+ Trail', C_CYAN),
        (3.05, 1.2, 'plt.pause(0.025)\n~40 fps', C_BLUE),
    ]
    for x, y, lbl, col in ta_steps:
        styled_box(ax, x, y, 4.8, 0.65, lbl, col, fontsize=8)
        if y < 4.3:
            arrow(ax, x, y + 0.65/2 + 0.32, x, y + 0.65/2 + 0.02 + 0.33)

    # Thread B (Daemon)
    tb = FancyBboxPatch((7.2, 0.4), 5.5, 5.0, boxstyle='round,pad=0.1',
                        facecolor='#1a0a0a', edgecolor=C_GREEN, lw=2, alpha=0.7)
    ax.add_patch(tb)
    ax.text(9.95, 5.2, 'Thread B  (Daemon / Camera)',
            ha='center', color=C_GREEN, fontsize=11, fontweight='bold')

    tb_steps = [
        (9.95, 4.3, 'cv2.VideoCapture\nOpen webcam', C_GREEN),
        (9.95, 3.3, 'lmker.detect_for_video\nMediaPipe (every frame)', C_GREEN),
        (9.95, 2.3, 'yolo(frame)\nYOLOv8n (every 4th frame)', C_RED),
        (9.95, 1.2, 'cv2.waitKey(1)\nAR render + show', C_ORANGE),
    ]
    for x, y, lbl, col in tb_steps:
        styled_box(ax, x, y, 4.8, 0.65, lbl, col, fontsize=8)
        if y < 4.3:
            arrow(ax, x, y + 0.65/2 + 0.32, x, y + 0.65/2 + 0.02 + 0.33)

    # AppState en el centro
    state_box = FancyBboxPatch((5.7, 2.2), 1.6, 1.6,
                               boxstyle='round,pad=0.1',
                               facecolor='#1a0a3a', edgecolor=C_PURPLE, lw=2)
    ax.add_patch(state_box)
    ax.text(6.5, 3.1, '🔒\nApp\nState',
            ha='center', va='center', color=C_PURPLE,
            fontsize=9, fontweight='bold')

    # Flechas bidireccionales al estado
    arrow(ax, 5.8, 3.0, 6.0, 3.0, color=C_CYAN, lw=1.5)
    arrow(ax, 6.0, 2.8, 5.8, 2.8, color=C_CYAN, lw=1.5)
    arrow(ax, 7.2, 3.0, 7.0, 3.0, color=C_GREEN, lw=1.5)
    arrow(ax, 7.0, 2.8, 7.2, 2.8, color=C_GREEN, lw=1.5)
    ax.text(6.5, 1.8, 'threading.Lock()', color='#aaaaaa', fontsize=7,
            ha='center', style='italic')

    plt.tight_layout()
    plt.savefig('docs/threading_model.png', dpi=150, bbox_inches='tight',
                facecolor=BG)
    plt.close()
    print('[OK] docs/threading_model.png')


if __name__ == '__main__':
    print('Generando diagramas...')
    diagram_system_overview()
    diagram_dl_pipeline()
    diagram_ar_pipeline()
    diagram_hand_landmarks()
    diagram_threading()
    print('\n✓ Todos los diagramas generados en docs/')
