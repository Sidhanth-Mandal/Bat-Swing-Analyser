"""
bat_3d.py — Real-time 3D Cricket Bat Visualizer + Swing Analyser
=================================================================
Left  : 3-D OpenGL bat that rotates with sensor orientation
Right : Live swing-analysis panel (11 metrics)

Requirements:
    pip install pyserial pygame PyOpenGL ahrs numpy

Usage:
    Set COM_PORT / BAUD below, then:
    python bat_3d.py
    Press R to reset swing metrics.
"""

import sys, time, threading, queue
import serial
import numpy as np
import pygame
from pygame.locals import *
from OpenGL.GL import *
from OpenGL.GLU import *
from ahrs.filters import Madgwick
from collections import deque

# ──────────────────────────────────────────────
#  CONFIG
# ──────────────────────────────────────────────
COM_PORT    = "COM6"
BAUD        = 115200

OFFSETS = {
    'AccX': 0,
    'AccY': 0,
    'AccZ': 0,
    'GyroX': 0,
    'GyroY': 0,
    'GyroZ': 0,
    'MagX': -71.41,
    'MagY': -39.071099999999994,
    'MagZ': -48.3195,
}

SMOOTH_ALPHA   = 0.25          # HUD smoothing
SAMPLE_RATE    = 100           # Hz
SWEET_SPOT_M   = 0.60          # distance from handle to sweet spot (m)
BAT_MASS_KG    = 1.20          # approximate bat mass (kg)
SPEED_THRESH   = 0.40          # m/s — gyro magnitude to start detecting swing
IMPACT_THRESH  = 2.0           # m/s — minimum speed to count as impact zone

# ──────────────────────────────────────────────
#  WINDOW LAYOUT
# ──────────────────────────────────────────────
WIN_W, WIN_H = 1380, 720
OGL_W        = 920             # width of the 3-D viewport
PANEL_W      = WIN_W - OGL_W   # = 460  (right stats panel)

# ──────────────────────────────────────────────
#  COLORS
# ──────────────────────────────────────────────
BG          = (0.06, 0.07, 0.12)
GRIP_A      = (0.08, 0.08, 0.08)
GRIP_B      = (0.22, 0.08, 0.04)
WOOD_DARK   = (0.52, 0.32, 0.12)
WOOD_LIGHT  = (0.84, 0.64, 0.28)
WOOD_EDGE   = (0.40, 0.25, 0.07)
RIDGE_COL   = (0.72, 0.52, 0.18)
GRID_COL    = (0.12, 0.15, 0.22)

# Panel colors (pygame RGB)
P_BG        = ( 10,  13,  22)
P_HEADER    = ( 18,  22,  36)
P_LINE      = ( 30,  36,  55)
P_TITLE     = (200, 215, 255)
P_LABEL     = (130, 140, 170)
P_VAL       = (240, 240, 255)
P_ACCENT1   = (100, 200, 255)
P_ACCENT2   = (120, 255, 160)
P_ACCENT3   = (255, 180,  80)
P_ACCENT4   = (255, 100, 100)
P_PHASE_COL = {
    'idle':          ( 80,  90, 120),
    'backlift':      (255, 200,  60),
    'downswing':     ( 80, 200, 255),
    'followthrough': (100, 255, 140),
}

# ──────────────────────────────────────────────
#  SWING ANALYSER
# ──────────────────────────────────────────────
class SwingAnalyzer:
    """Detects swing phases from IMU data and calculates 11 metrics."""

    def __init__(self):
        self.speed_hist  = deque(maxlen=400)
        self.pitch_hist  = deque(maxlen=400)
        self.yaw_hist    = deque(maxlen=400)
        self.time_hist   = deque(maxlen=400)
        self.reset()

    def reset(self):
        self.phase              = 'idle'
        self.max_speed          = 0.0
        self.impact_speed       = 0.0
        self.power_J            = 0.0
        self.backlift_angle     = 0.0
        self.downswing_angle    = 0.0
        self.followthrough_angle= 0.0
        self.efficiency         = 0.0
        self.time_to_impact     = 0.0
        self.backlift_dir       = 0.0
        self.downswing_dir      = 0.0
        self.face_angle         = 0.0
        # internal tracking
        self._swing_t0          = None
        self._impact_t          = None
        self._pitch_top         = None
        self._pitch_impact      = None
        self._pitch_start       = None
        self._peak_speed        = 0.0
        self._followthrough_base= None

    def _tip_speed(self, gx, gy, gz):
        """Angular velocity magnitude × sweet-spot distance → m/s."""
        return np.sqrt(gx**2 + gy**2 + gz**2) * SWEET_SPOT_M

    def update(self, gx, gy, gz, pitch, yaw, roll, t):
        speed = self._tip_speed(gx, gy, gz)
        self.speed_hist.append(speed)
        self.pitch_hist.append(pitch)
        self.yaw_hist.append(yaw)
        self.time_hist.append(t)

        if speed > self.max_speed:
            self.max_speed = speed

        ph = self.phase

        # ── IDLE ───────────────────────────────
        if ph == 'idle':
            if speed > SPEED_THRESH and len(self.pitch_hist) >= 5:
                delta = list(self.pitch_hist)[-1] - list(self.pitch_hist)[-5]
                if delta > 1.0:                        # pitch rising  → back-lift
                    self.phase        = 'backlift'
                    self._swing_t0    = t
                    self._pitch_start = pitch
                    self._pitch_top   = pitch
                    self.backlift_dir = yaw
                elif delta < -1.0:                     # pitch falling straight away
                    self.phase        = 'downswing'
                    self._swing_t0    = t
                    self._pitch_top   = pitch
                    self._pitch_start = pitch
                    self._peak_speed  = 0.0
                    self.downswing_dir= yaw

        # ── BACK-LIFT ──────────────────────────
        elif ph == 'backlift':
            if pitch > (self._pitch_top or pitch):
                self._pitch_top   = pitch
                self.backlift_dir = yaw

            self.backlift_angle = abs((self._pitch_top or 0) - (self._pitch_start or 0))

            # transition to downswing: pitch reverses
            if len(self.pitch_hist) >= 5:
                delta = list(self.pitch_hist)[-1] - list(self.pitch_hist)[-5]
                if delta < -1.5:
                    self.phase         = 'downswing'
                    self._peak_speed   = 0.0
                    self._pitch_impact = pitch
                    self.downswing_dir = yaw

        # ── DOWNSWING ──────────────────────────
        elif ph == 'downswing':
            if speed > self._peak_speed:
                self._peak_speed   = speed
                self._pitch_impact = pitch
                self.face_angle    = roll
                self._impact_t     = t
                if self._swing_t0:
                    self.time_to_impact = t - self._swing_t0

            # update downswing angle continuously
            self.downswing_angle = abs((self._pitch_top or 0) - (self._pitch_impact or 0))

            # transition: speed drops significantly after peak
            if (self._peak_speed > IMPACT_THRESH and
                    speed < self._peak_speed * 0.60):
                self.impact_speed          = self._peak_speed
                I                          = BAT_MASS_KG * SWEET_SPOT_M**2
                omega_impact               = self.impact_speed / SWEET_SPOT_M
                self.power_J               = 0.5 * I * omega_impact**2
                self.efficiency            = ((self.impact_speed / self.max_speed * 100)
                                               if self.max_speed > 0 else 0.0)
                self._followthrough_base   = pitch
                self.phase                 = 'followthrough'

        # ── FOLLOW-THROUGH ─────────────────────
        elif ph == 'followthrough':
            if self._followthrough_base is not None:
                self.followthrough_angle = abs(pitch - self._followthrough_base)

            # return to idle when speed drops low
            if speed < 0.25 and len(self.speed_hist) >= 10:
                if max(list(self.speed_hist)[-10:]) < 0.30:
                    self.phase = 'idle'

    @property
    def metrics(self):
        return {
            'Maximum Bat Speed':       (self.max_speed,          'm/s',  P_ACCENT1),
            'Bat Speed at Impact':     (self.impact_speed,       'm/s',  P_ACCENT2),
            'Power Generated':         (self.power_J,            'J',    P_ACCENT3),
            'Back-lift Angle':         (self.backlift_angle,     '°',    P_ACCENT2),
            'Downswing Angle':         (self.downswing_angle,    '°',    P_ACCENT1),
            'Follow-through Angle':    (self.followthrough_angle,'°',    P_ACCENT2),
            'Efficiency':              (self.efficiency,         '%',    P_ACCENT3),
            'Time to Impact':          (self.time_to_impact,     's',    P_ACCENT1),
            'Back-lift Dir Angle':     (self.backlift_dir,       '°',    P_ACCENT4),
            'Downswing Dir Angle':     (self.downswing_dir,      '°',    P_ACCENT4),
            'Bat Face Angle':          (self.face_angle,         '°',    P_ACCENT3),
        }


# ──────────────────────────────────────────────
#  BAT GEOMETRY HELPERS
# ──────────────────────────────────────────────
H_R   = 0.18
H_LEN = 3.0
H_END = H_LEN
B_W   = 1.5
B_T   = 0.35
B_LEN = 5.5
B_END = H_END + B_LEN


def _box(x0,x1,y0,y1,z0,z1,color,edge=None):
    v = [(x0,y0,z0),(x1,y0,z0),(x1,y1,z0),(x0,y1,z0),
         (x0,y0,z1),(x1,y0,z1),(x1,y1,z1),(x0,y1,z1)]
    faces   = [(0,1,2,3),(7,6,5,4),(0,1,5,4),(3,2,6,7),(0,3,7,4),(1,2,6,5)]
    normals = [(0,0,-1),(0,0,1),(0,-1,0),(0,1,0),(-1,0,0),(1,0,0)]
    glColor3fv(color)
    glBegin(GL_QUADS)
    for i,f in enumerate(faces):
        glNormal3fv(normals[i])
        for vi in f: glVertex3fv(v[vi])
    glEnd()
    if edge:
        edges = [(0,1),(1,2),(2,3),(3,0),(4,5),(5,6),(6,7),(7,4),(0,4),(1,5),(2,6),(3,7)]
        glColor3fv(edge); glLineWidth(1.4)
        glBegin(GL_LINES)
        for e in edges: glVertex3fv(v[e[0]]); glVertex3fv(v[e[1]])
        glEnd()


def _cylinder(r,y0,y1,segs=18,color=(0.5,0.3,0.1)):
    glColor3fv(color)
    a  = [2*np.pi*i/segs for i in range(segs+1)]
    cx = [r*np.cos(t) for t in a]
    cz = [r*np.sin(t) for t in a]
    glBegin(GL_QUAD_STRIP)
    for i in range(segs+1):
        glNormal3f(np.cos(a[i]),0,np.sin(a[i]))
        glVertex3f(cx[i],y0,cz[i]); glVertex3f(cx[i],y1,cz[i])
    glEnd()
    for y,ny in ((y1,1),(y0,-1)):
        glBegin(GL_TRIANGLE_FAN)
        glNormal3f(0,ny,0); glVertex3f(0,y,0)
        pts = range(segs+1) if ny==1 else reversed(range(segs+1))
        for i in pts: glVertex3f(cx[i],y,cz[i])
        glEnd()


def draw_bat():
    band = (H_LEN*0.85)/10
    for i in range(10):
        _cylinder(H_R+0.025, i*band, (i+1)*band, segs=20,
                  color=GRIP_A if i%2==0 else GRIP_B)
    _cylinder(H_R, 0, H_END, segs=20, color=WOOD_DARK)

    splice,n = 0.5, 12
    for i in range(n):
        t0,t1 = i/n,(i+1)/n
        x0=H_R+t0*(B_W/2-H_R); x1=H_R+t1*(B_W/2-H_R)
        z0=H_R+t0*(B_T/2-H_R); z1=H_R+t1*(B_T/2-H_R)
        y0=H_END+t0*splice;     y1=H_END+t1*splice
        _box(-(x0+x1)/2,(x0+x1)/2,y0,y1,-(z0+z1)/2,(z0+z1)/2,WOOD_LIGHT)

    bx,bz = B_W/2,B_T/2
    by0,by1 = H_END+splice, B_END-0.6
    _box(-bx,bx,by0,by1,-bz,bz, WOOD_LIGHT, WOOD_EDGE)
    _box(-0.07,0.07,by0,by1,-bz-0.05,bz+0.05, RIDGE_COL)

    segs=14; tc=B_END-0.55; tr=0.55
    for s in (1,-1):
        glColor3fv(WOOD_LIGHT)
        glBegin(GL_TRIANGLE_FAN)
        glNormal3f(0,0,s); glVertex3f(0,tc,s*bz)
        for i in range(segs+1):
            aa=np.pi*i/segs
            glVertex3f(bx*np.cos(aa), tc+tr*np.sin(aa), s*bz)
        glEnd()
    glColor3fv(WOOD_LIGHT)
    glBegin(GL_QUAD_STRIP)
    for i in range(segs+1):
        aa=np.pi*i/segs
        x=bx*np.cos(aa); y=tc+tr*np.sin(aa)
        nx=np.cos(aa)/bx; ny=np.sin(aa)/tr
        nv=np.array([nx,ny,0]); nv/=np.linalg.norm(nv)+1e-9
        glNormal3fv(nv)
        glVertex3f(x,y,-bz); glVertex3f(x,y,bz)
    glEnd()


def draw_grid(size=8,step=1.0,y=-(B_END+0.3)):
    glColor3fv(GRID_COL); glLineWidth(1.0)
    glBegin(GL_LINES)
    for i in range(-size,size+1):
        glVertex3f(i*step,y,-size*step); glVertex3f(i*step,y, size*step)
        glVertex3f(-size*step,y,i*step); glVertex3f( size*step,y,i*step)
    glEnd()


def draw_axes():
    glLineWidth(3.0)
    glBegin(GL_LINES)
    glColor3f(1,.2,.2);  glVertex3f(0,0,0); glVertex3f(1.5,0,0)
    glColor3f(.2,1,.2);  glVertex3f(0,0,0); glVertex3f(0,1.5,0)
    glColor3f(.3,.5,1);  glVertex3f(0,0,0); glVertex3f(0,0,1.5)
    glEnd(); glLineWidth(1.0)


# ──────────────────────────────────────────────
#  QUATERNION → COLUMN-MAJOR GL MATRIX
# ──────────────────────────────────────────────
def quat_to_gl(q):
    w,x,y,z = q/(np.linalg.norm(q)+1e-12)
    x = -x   # roll correction
    R = np.array([
        [1-2*(y*y+z*z), 2*(x*y-w*z),   2*(x*z+w*y)],
        [2*(x*y+w*z),   1-2*(x*x+z*z), 2*(y*z-w*x)],
        [2*(x*z-w*y),   2*(y*z+w*x),   1-2*(x*x+y*y)],
    ], dtype=np.float32)
    m = np.eye(4,dtype=np.float32); m[:3,:3]=R.T
    return m.flatten()


# ──────────────────────────────────────────────
#  LIGHTING
# ──────────────────────────────────────────────
def setup_lighting():
    glEnable(GL_LIGHTING); glEnable(GL_LIGHT0); glEnable(GL_LIGHT1)
    glEnable(GL_COLOR_MATERIAL)
    glColorMaterial(GL_FRONT_AND_BACK, GL_AMBIENT_AND_DIFFUSE)
    glLightModeli(GL_LIGHT_MODEL_TWO_SIDE, GL_TRUE)
    glShadeModel(GL_SMOOTH)
    glLightfv(GL_LIGHT0,GL_POSITION,[5.,-8.,6.,0.])
    glLightfv(GL_LIGHT0,GL_DIFFUSE, [1.,0.92,0.80,1.])
    glLightfv(GL_LIGHT0,GL_AMBIENT, [0.18,0.18,0.22,1.])
    glLightfv(GL_LIGHT0,GL_SPECULAR,[0.60,0.55,0.45,1.])
    glLightfv(GL_LIGHT1,GL_POSITION,[-5.,-2.,-5.,0.])
    glLightfv(GL_LIGHT1,GL_DIFFUSE, [0.25,0.30,0.45,1.])
    glLightfv(GL_LIGHT1,GL_AMBIENT, [0.,0.,0.,1.])
    glMaterialfv(GL_FRONT_AND_BACK,GL_SPECULAR,[0.5,0.45,0.3,1.])
    glMaterialf (GL_FRONT_AND_BACK,GL_SHININESS,40.)


# ──────────────────────────────────────────────
#  SIDE PANEL DRAWING  (pure pygame 2-D)
# ──────────────────────────────────────────────
def draw_panel(surf: pygame.Surface, analyzer: SwingAnalyzer,
               roll, pitch, yaw, fps, speed_hist):
    """Draw the analytics panel onto 'surf' (size = PANEL_W × WIN_H)."""
    PW, PH = surf.get_size()

    # fonts (created lazily on first call to avoid pre-init issues)
    if not hasattr(draw_panel, '_fonts'):
        draw_panel._fonts = {
            'title':  pygame.font.SysFont("Segoe UI",    18, bold=True),
            'header': pygame.font.SysFont("Segoe UI",    13, bold=True),
            'label':  pygame.font.SysFont("Consolas",    13),
            'val':    pygame.font.SysFont("Consolas",    15, bold=True),
            'phase':  pygame.font.SysFont("Segoe UI",    14, bold=True),
            'hint':   pygame.font.SysFont("Segoe UI",    11),
        }
    F = draw_panel._fonts

    surf.fill(P_BG)

    # separator line
    pygame.draw.line(surf, P_LINE, (0, 0), (0, PH), 2)

    y = 0

    # ── Title bar ────────────────────────────
    pygame.draw.rect(surf, P_HEADER, (0, y, PW, 42))
    pygame.draw.line(surf, P_LINE, (0, 42), (PW, 42), 1)
    t = F['title'].render("🏏  SWING ANALYSER", True, P_TITLE)
    surf.blit(t, (PW//2 - t.get_width()//2, 11))
    y += 42

    # ── Phase badge ──────────────────────────
    phase      = analyzer.phase
    phase_col  = P_PHASE_COL.get(phase, P_LABEL)
    phase_txt  = phase.upper().replace('FOLLOWTHROUGH','FOLLOW-THRU')
    pygame.draw.rect(surf, phase_col, (10, y+8, PW-20, 28), border_radius=6)
    pt = F['phase'].render(f"Phase:  {phase_txt}", True, (10,12,20))
    surf.blit(pt, (PW//2 - pt.get_width()//2, y+13))
    y += 46

    # ── Orientation ──────────────────────────
    pygame.draw.rect(surf, P_HEADER, (0, y, PW, 22))
    surf.blit(F['header'].render("LIVE ORIENTATION", True, P_LABEL), (12, y+4))
    y += 22

    orient = [
        ("Roll",  f"{roll:+7.1f}°",  P_ACCENT4),
        ("Pitch", f"{pitch:+7.1f}°", P_ACCENT2),
        ("Yaw",   f"{yaw:+7.1f}°",   P_ACCENT1),
    ]
    for lbl, val, col in orient:
        surf.blit(F['label'].render(lbl, True, P_LABEL), (16, y+3))
        v = F['val'].render(val, True, col)
        surf.blit(v, (PW - v.get_width() - 14, y+2))
        pygame.draw.line(surf, P_LINE, (10, y+22), (PW-10, y+22), 1)
        y += 24

    y += 4

    # ── Speed mini-chart ─────────────────────
    CHART_H = 52
    pygame.draw.rect(surf, P_HEADER, (0, y, PW, 20))
    surf.blit(F['header'].render("TIP SPEED  (m/s)", True, P_LABEL), (12, y+4))
    y += 20
    chart_rect = pygame.Rect(10, y+2, PW-20, CHART_H)
    pygame.draw.rect(surf, (14,18,30), chart_rect, border_radius=4)

    if len(speed_hist) > 1:
        pts = list(speed_hist)[-min(len(speed_hist), PW-22):]
        max_v = max(max(pts), 0.5)
        coords = []
        for i, v in enumerate(pts):
            sx = chart_rect.x + int(i*(chart_rect.w-1)/max(len(pts)-1,1))
            sy = chart_rect.bottom - int(v/max_v * (CHART_H-4)) - 2
            coords.append((sx, sy))
        if len(coords) >= 2:
            pygame.draw.lines(surf, P_ACCENT1, False, coords, 2)
        # current speed dot
        cx, cy = coords[-1]
        pygame.draw.circle(surf, (255,255,255), (cx,cy), 3)

    y += CHART_H + 8

    # ── Metrics ──────────────────────────────
    pygame.draw.rect(surf, P_HEADER, (0, y, PW, 22))
    surf.blit(F['header'].render("SWING METRICS  (press R to reset)", True, P_LABEL),
              (12, y+4))
    y += 22

    metrics = analyzer.metrics
    for label, (val, unit, col) in metrics.items():
        # label
        lb = F['label'].render(label, True, P_LABEL)
        surf.blit(lb, (14, y+3))

        # value
        if unit == 's':
            vstr = f"{val:.2f} {unit}"
        elif unit == '%':
            vstr = f"{val:.1f}{unit}"
        elif unit == 'J':
            vstr = f"{val:.1f} {unit}"
        else:
            vstr = f"{val:.1f} {unit}"

        vb = F['val'].render(vstr, True, col)
        surf.blit(vb, (PW - vb.get_width() - 14, y+2))

        # thin bar proportional to value (clamped visual)
        MAX_BARS = {'m/s':12, 'J':20, '°':180, '%':100, 's':3}
        max_v = MAX_BARS.get(unit, 10)
        bar_frac = min(abs(val)/max((max_v,0.01)), 1.0)
        bar_w = int((PW - 28) * bar_frac)
        if bar_w > 0:
            pygame.draw.rect(surf, (*col, 80),
                             pygame.Rect(14, y+20, bar_w, 3))

        pygame.draw.line(surf, P_LINE, (10, y+24), (PW-10, y+24), 1)
        y += 26

    # ── FPS ──────────────────────────────────
    fps_t = F['hint'].render(f"FPS: {fps:.0f}", True, P_LABEL)
    surf.blit(fps_t, (PW - fps_t.get_width() - 10, PH - 20))


# ──────────────────────────────────────────────
#  HUD TEXTURE  (full-window overlay)
# ──────────────────────────────────────────────
_hud_tex = None

def _ensure_hud_tex(w, h):
    global _hud_tex
    if _hud_tex is None:
        _hud_tex = glGenTextures(1)
    glBindTexture(GL_TEXTURE_2D, _hud_tex)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, w, h, 0, GL_RGBA, GL_UNSIGNED_BYTE, None)


def upload_and_blit_hud(panel_surf: pygame.Surface, W, H, panel_x):
    """Composite panel_surf into an RGBA texture and blit it over the screen."""
    full = pygame.Surface((W, H), pygame.SRCALPHA)
    full.fill((0,0,0,0))
    full.blit(panel_surf, (panel_x, 0))

    raw = pygame.image.tostring(full, "RGBA", True)
    glBindTexture(GL_TEXTURE_2D, _hud_tex)
    glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, W, H, GL_RGBA, GL_UNSIGNED_BYTE, raw)

    glMatrixMode(GL_PROJECTION); glPushMatrix(); glLoadIdentity()
    glOrtho(0, W, 0, H, -1, 1)
    glMatrixMode(GL_MODELVIEW);  glPushMatrix(); glLoadIdentity()

    glDisable(GL_DEPTH_TEST); glDisable(GL_LIGHTING)
    glEnable(GL_TEXTURE_2D); glEnable(GL_BLEND)
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
    glColor4f(1,1,1,1)

    glBegin(GL_QUADS)
    glTexCoord2f(0,0); glVertex2f(0,0)
    glTexCoord2f(1,0); glVertex2f(W,0)
    glTexCoord2f(1,1); glVertex2f(W,H)
    glTexCoord2f(0,1); glVertex2f(0,H)
    glEnd()

    glDisable(GL_TEXTURE_2D)
    glEnable(GL_DEPTH_TEST); glEnable(GL_LIGHTING)
    glMatrixMode(GL_PROJECTION); glPopMatrix()
    glMatrixMode(GL_MODELVIEW);  glPopMatrix()


# ──────────────────────────────────────────────
#  DATA RECEIVER  (background thread — Serial only)
# ──────────────────────────────────────────────
class DataReceiver:
    """
    Background thread: reads CSV lines from ESP32 via Serial (COM6).
    Lines are put into self.q as strings for the main thread to consume.
    Auto-reconnects on disconnect / port error.
    """
    def __init__(self):
        self.q       = queue.Queue(maxsize=512)
        self._stop   = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self._thread.start()

    def stop(self):
        self._stop.set()

    def _run(self):
        print(f"[DataReceiver] Serial mode → {COM_PORT} @ {BAUD}")
        while not self._stop.is_set():
            try:
                ser = serial.Serial(COM_PORT, BAUD, timeout=1)
                time.sleep(2)
                print("[DataReceiver] Serial connected ✓")
                while not self._stop.is_set():
                    line = ser.readline().decode(errors='ignore').strip()
                    if line and not self.q.full():
                        self.q.put(line)
                ser.close()
            except Exception as e:
                print(f"[DataReceiver] Serial error: {e} — retrying in 2s …")
                time.sleep(2)


def euler_to_quat(roll_deg, pitch_deg, yaw_deg):
    """Convert Euler angles (degrees) to quaternion [w,x,y,z]."""
    r = np.radians(roll_deg  / 2)
    p = np.radians(pitch_deg / 2)
    y = np.radians(yaw_deg   / 2)
    cr,sr = np.cos(r),np.sin(r)
    cp,sp = np.cos(p),np.sin(p)
    cy,sy = np.cos(y),np.sin(y)
    w = cr*cp*cy + sr*sp*sy
    x = sr*cp*cy - cr*sp*sy
    y_ = cr*sp*cy + sr*cp*sy
    z  = cr*cp*sy - sr*sp*cy
    return np.array([w,x,y_,z])


# ──────────────────────────────────────────────
#  MAIN
# ──────────────────────────────────────────────
def main():
    global _hud_tex

    receiver = DataReceiver()
    receiver.start()

    madgwick   = Madgwick(sampleperiod=1/SAMPLE_RATE, beta=0.1)
    q          = np.array([1.,0.,0.,0.])
    using_euler = False   # set True when ESP32 sends 3-value euler data
    analyzer = SwingAnalyzer()

    roll_s = pitch_s = yaw_s = 0.0
    speed_display = deque(maxlen=200)   # tip speed for mini-chart

    pygame.init()
    screen = pygame.display.set_mode((WIN_W, WIN_H), DOUBLEBUF | OPENGL | RESIZABLE)
    pygame.display.set_caption("🏏 Bat Swing Analyser")

    glEnable(GL_DEPTH_TEST); glDepthFunc(GL_LEQUAL)
    setup_lighting()

    glMatrixMode(GL_PROJECTION); glLoadIdentity()
    gluPerspective(50, OGL_W/WIN_H, 0.1, 150.)
    glMatrixMode(GL_MODELVIEW)

    _ensure_hud_tex(WIN_W, WIN_H)

    panel_surf = pygame.Surface((PANEL_W, WIN_H))

    clock  = pygame.time.Clock()
    prev_t = time.time()

    print("[bat_3d] Running — move the bat!  Press R to reset metrics.\n")

    while True:
        # ── Events ────────────────────────────
        for ev in pygame.event.get():
            if ev.type == QUIT:
                receiver.stop(); pygame.quit(); sys.exit()
            if ev.type == KEYDOWN:
                if ev.key == K_ESCAPE:
                    receiver.stop(); pygame.quit(); sys.exit()
                if ev.key == K_r:
                    analyzer.reset()
                    print("[bat_3d] Metrics reset.")
            if ev.type == VIDEORESIZE:
                pass  # handled by pygame automatically

        # ── Drain receiver queue ──────────────
        now = time.time()
        MAX_PER_FRAME = 20
        processed = 0
        while not receiver.q.empty() and processed < MAX_PER_FRAME:
            raw = receiver.q.get_nowait()
            processed += 1

            if not raw or raw == "START":
                continue
            parts = raw.split(',')

            # ── 9-value raw IMU + Madgwick ────
            if len(parts) == 9:
                using_euler = False
                try:
                    vals = list(map(float, parts))
                except ValueError:
                    continue
                ax_r,ay_r,az_r,gx_r,gy_r,gz_r,mx_r,my_r,mz_r = vals
                acc_x=(ax_r-OFFSETS['AccX'])/16384.
                acc_y=(ay_r-OFFSETS['AccY'])/16384.
                acc_z=(az_r-OFFSETS['AccZ'])/16384.
                gx=(gx_r-OFFSETS['GyroX'])*(np.pi/180.)/131.
                gy=(gy_r-OFFSETS['GyroY'])*(np.pi/180.)/131.
                gz=(gz_r-OFFSETS['GyroZ'])*(np.pi/180.)/131.
                mx=mx_r-OFFSETS['MagX']
                my=my_r-OFFSETS['MagY']
                mz=mz_r-OFFSETS['MagZ']
                q = madgwick.updateMARG(q,gyr=[gx,gy,gz],
                                          acc=[acc_x,acc_y,acc_z],
                                          mag=[mx,my,mz])
                w,xq,yq,zq = q
                roll_raw  = -np.degrees(np.arctan2(2*(w*xq+yq*zq),1-2*(xq*xq+yq*yq)))
                pitch_raw =  np.degrees(np.arcsin(np.clip(2*(w*yq-zq*xq),-1,1)))
                yaw_raw   =  np.degrees(np.arctan2(2*(w*zq+xq*yq),1-2*(yq*yq+zq*zq)))
                tip_v = np.sqrt(gx**2+gy**2+gz**2)*SWEET_SPOT_M
                analyzer.update(gx,gy,gz, pitch_raw, yaw_raw, roll_raw, now)

            # ── 3-value Euler (WiFi firmware) ─
            elif len(parts) == 3:
                using_euler = True
                try:
                    roll_raw, pitch_raw, yaw_raw = map(float, parts)
                except ValueError:
                    continue
                # Reconstruct quaternion from euler for 3-D rendering
                q = euler_to_quat(roll_raw, pitch_raw, yaw_raw)
                # Estimate gyro from euler delta (approx, for speed chart)
                dt = max(now - prev_t, 1e-4)
                dp = abs(pitch_raw - pitch_s) / dt
                tip_v = (dp * np.pi/180.) * SWEET_SPOT_M
                # Pass synthetic gyr values for analyzer
                analyzer.update(0, dp*np.pi/180., 0,
                                pitch_raw, yaw_raw, roll_raw, now)

            else:
                continue

            a = SMOOTH_ALPHA
            roll_s  = roll_s *(1-a)+roll_raw *a
            pitch_s = pitch_s*(1-a)+pitch_raw*a
            yaw_s   = yaw_s  *(1-a)+yaw_raw  *a
            speed_display.append(tip_v)
            prev_t = now

        # ── 3-D render — left viewport ────────
        glViewport(0, 0, OGL_W, WIN_H)
        glMatrixMode(GL_PROJECTION); glLoadIdentity()
        gluPerspective(50, OGL_W/WIN_H, 0.1, 150.)
        glMatrixMode(GL_MODELVIEW)

        glClearColor(*BG, 1.0)
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)

        glLoadIdentity()
        gluLookAt(0,4,18,   0,-4,0,  0,1,0)

        glLightfv(GL_LIGHT0,GL_POSITION,[5.,-8.,6.,0.])
        glLightfv(GL_LIGHT1,GL_POSITION,[-5.,-2.,-5.,0.])

        glDisable(GL_LIGHTING)
        draw_grid(); draw_axes()
        glEnable(GL_LIGHTING)

        glPushMatrix()
        glMultMatrixf(quat_to_gl(q))
        glRotatef(180, 0,0,1)          # handle up, blade down; Z-flip keeps face axis
        draw_bat()
        glPopMatrix()

        # ── Draw stats panel (pygame 2-D) ─────
        glViewport(0, 0, WIN_W, WIN_H)   # full window for overlay

        draw_panel(panel_surf, analyzer,
                   roll_s, pitch_s, yaw_s,
                   clock.get_fps(), speed_display)

        _ensure_hud_tex(WIN_W, WIN_H)
        upload_and_blit_hud(panel_surf, WIN_W, WIN_H, OGL_W)

        pygame.display.flip()
        clock.tick(60)

    receiver.stop()


if __name__ == "__main__":
    main()
