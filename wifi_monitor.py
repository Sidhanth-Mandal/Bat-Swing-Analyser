"""
serial_monitor.py — ESP32 Serial Monitor + Raw Sensor Data Viewer
==================================================================
Connects to COM6 at 115200 baud.
Shows live connection status and every raw CSV line from the ESP32.

Usage:
    python wifi_monitor.py          (same filename kept for compatibility)

Requirements:
    pip install pyserial pygame
"""

import sys
import threading
import queue
import time
from collections import deque

import serial
import pygame
from pygame.locals import QUIT, KEYDOWN, K_ESCAPE, K_c

# ──────────────────────────────────────────────
#  CONFIG
# ──────────────────────────────────────────────
COM_PORT   = "COM6"
BAUD       = 115200
MAX_LINES  = 35          # raw lines in the scrollable log
WIN_W      = 860
WIN_H      = 700

# ──────────────────────────────────────────────
#  COLORS  (dark neon theme)
# ──────────────────────────────────────────────
C_BG      = (8,  10,  20)
C_PANEL   = (14, 17,  30)
C_BORDER  = (30, 40,  70)
C_TITLE   = (210, 225, 255)
C_LABEL   = (110, 130, 165)
C_GREEN   = (50,  230, 120)
C_RED     = (255,  70,  80)
C_YELLOW  = (255, 200,  50)
C_CYAN    = (80,  210, 255)
C_WHITE   = (230, 235, 255)
C_DIM     = (55,   65,  90)
C_ACCENT  = (160, 100, 255)
C_ORANGE  = (255, 140,  50)

IMU_LABELS   = ["AccX", "AccY", "AccZ", "GyroX", "GyroY", "GyroZ", "MagX", "MagY", "MagZ"]
EULER_LABELS = ["Roll", "Pitch", "Yaw"]


# ──────────────────────────────────────────────
#  Serial Receiver Thread
# ──────────────────────────────────────────────
class SerialReceiver:
    def __init__(self):
        self.q           = queue.Queue(maxsize=1024)
        self.connected   = False
        self.packets_rx  = 0
        self.last_rx_t   = None
        self._stop       = threading.Event()
        self._thread     = threading.Thread(target=self._run, daemon=True)
        self.status_msg  = f"Opening {COM_PORT}…"
        self._ser        = None

    def start(self):
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._ser and self._ser.is_open:
            try:
                self._ser.close()
            except Exception:
                pass

    def _run(self):
        while not self._stop.is_set():
            try:
                self._ser = serial.Serial(COM_PORT, BAUD, timeout=1)
                time.sleep(1.5)                          # let ESP32 boot
                self.connected  = True
                self.status_msg = f"Connected  {COM_PORT} @ {BAUD} baud"
                print(f"[SerialReceiver] {COM_PORT} opened ✓")
                while not self._stop.is_set():
                    line = self._ser.readline().decode(errors="ignore").strip()
                    if line:
                        self.packets_rx += 1
                        self.last_rx_t   = time.time()
                        if not self.q.full():
                            self.q.put(line)
            except serial.SerialException as e:
                self.connected  = False
                self.status_msg = f"Error: {e}"
                print(f"[SerialReceiver] {e} — retrying in 2 s…")
                time.sleep(2)
            except Exception as e:
                self.connected  = False
                self.status_msg = f"Error: {e}"
                time.sleep(2)
            finally:
                if self._ser and self._ser.is_open:
                    self._ser.close()
                self.connected = False
                if not self._stop.is_set():
                    self.status_msg = f"Disconnected — retrying {COM_PORT}…"


# ──────────────────────────────────────────────
#  Helpers
# ──────────────────────────────────────────────
def parse_line(raw: str):
    """Return (labels, values) or (None, raw_parts) if not numeric."""
    parts = raw.split(",")
    try:
        vals = list(map(float, parts))
    except ValueError:
        return None, None
    if len(vals) == 9:
        return IMU_LABELS, vals
    if len(vals) == 3:
        return EULER_LABELS, vals
    return None, vals


def draw_rounded_rect(surf, color, rect, radius=8, border=0, border_color=None):
    pygame.draw.rect(surf, color, rect, border_radius=radius)
    if border and border_color:
        pygame.draw.rect(surf, border_color, rect, border, border_radius=radius)


# ──────────────────────────────────────────────
#  MAIN
# ──────────────────────────────────────────────
def main():
    pygame.init()
    screen = pygame.display.set_mode((WIN_W, WIN_H), pygame.RESIZABLE)
    pygame.display.set_caption("🔌  ESP32 Serial Monitor — Raw Sensor Data")

    F = {
        "title":  pygame.font.SysFont("Segoe UI",   20, bold=True),
        "head":   pygame.font.SysFont("Segoe UI",   14, bold=True),
        "mono":   pygame.font.SysFont("Consolas",   13),
        "mono_b": pygame.font.SysFont("Consolas",   13, bold=True),
        "small":  pygame.font.SysFont("Segoe UI",   11),
        "status": pygame.font.SysFont("Segoe UI",   13, bold=True),
    }

    receiver    = SerialReceiver()
    receiver.start()

    log_lines   = deque(maxlen=MAX_LINES)   # raw string log
    last_parsed = None                       # (labels, vals) of latest parseable packet
    pkt_times   = deque(maxlen=200)
    clock       = pygame.time.Clock()

    running = True
    while running:
        # ── Events ────────────────────────────
        for ev in pygame.event.get():
            if ev.type == QUIT:
                running = False
            if ev.type == KEYDOWN:
                if ev.key == K_ESCAPE:
                    running = False
                if ev.key == K_c:
                    log_lines.clear()

        # ── Drain queue ───────────────────────
        while not receiver.q.empty():
            raw = receiver.q.get_nowait()
            log_lines.appendleft(raw)
            labels, vals = parse_line(raw)
            if vals is not None:
                last_parsed = (labels, vals)
                pkt_times.append(time.time())

        # ── Packet rate ───────────────────────
        now    = time.time()
        recent = [t for t in pkt_times if now - t < 1.0]
        pkt_hz = len(recent)

        W, H = screen.get_size()
        screen.fill(C_BG)
        pad = 14
        y   = pad

        # ══════════════════════════════════════
        #  TITLE BAR
        # ══════════════════════════════════════
        draw_rounded_rect(screen, C_PANEL, pygame.Rect(0, 0, W, 46))
        pygame.draw.line(screen, C_BORDER, (0, 46), (W, 46), 1)

        title_s = F["title"].render("🔌  ESP32  Serial Monitor", True, C_TITLE)
        screen.blit(title_s, (pad, 13))

        hint_s = F["small"].render("ESC quit     C clear log", True, C_DIM)
        screen.blit(hint_s, (W - hint_s.get_width() - pad, 16))
        y = 60

        # ══════════════════════════════════════
        #  CONNECTION STATUS CARD
        # ══════════════════════════════════════
        card_h = 90
        card   = pygame.Rect(pad, y, W - 2*pad, card_h)
        draw_rounded_rect(screen, C_PANEL, card, border=1, border_color=C_BORDER)

        conn_color = C_GREEN if receiver.connected else C_RED
        dot_x = card.x + 16
        dot_y = card.y + 18
        pygame.draw.circle(screen, conn_color, (dot_x, dot_y), 7)
        # pulsing ring when connected
        if receiver.connected:
            pulse  = abs((now % 1.0) - 0.5) * 2
            ring_r = int(9 + pulse * 5)
            pygame.draw.circle(screen, conn_color, (dot_x, dot_y), ring_r, 1)

        status_s = F["status"].render(receiver.status_msg, True, conn_color)
        screen.blit(status_s, (dot_x + 18, dot_y - 9))

        # Port info
        port_s = F["mono"].render(f"Port:  {COM_PORT}   Baud:  {BAUD}", True, C_LABEL)
        screen.blit(port_s, (card.x + 14, card.y + 38))

        # Packet count + rate
        pkt_s = F["mono"].render(
            f"Packets rx: {receiver.packets_rx:,}      Rate: {pkt_hz} pkt/s",
            True, C_CYAN)
        screen.blit(pkt_s, (card.x + 14, card.y + 62))

        # Last RX age
        if receiver.last_rx_t:
            age     = now - receiver.last_rx_t
            age_col = C_GREEN if age < 1.0 else (C_YELLOW if age < 3.0 else C_RED)
            age_s   = F["small"].render(f"Last packet: {age:.2f}s ago", True, age_col)
            screen.blit(age_s, (card.x + card.w - age_s.get_width() - 12, card.y + 64))

        y += card_h + 10

        # ══════════════════════════════════════
        #  LIVE SENSOR VALUES CARD
        # ══════════════════════════════════════
        lv_h    = 115
        lv_card = pygame.Rect(pad, y, W - 2*pad, lv_h)
        draw_rounded_rect(screen, C_PANEL, lv_card, border=1, border_color=C_BORDER)

        hdr_s = F["head"].render("LIVE SENSOR VALUES  (latest packet)", True, C_LABEL)
        screen.blit(hdr_s, (lv_card.x + 14, lv_card.y + 8))

        if last_parsed:
            labels, vals = last_parsed
            if len(vals) == 9:
                colours      = [C_RED]*3 + [C_GREEN]*3 + [C_CYAN]*3
                group_labels = ["─── Accel (LSB)", "─── Gyro (LSB)", "─── Mag (LSB)"]
                group_starts = [0, 3, 6]
            else:                                # euler
                colours      = [C_RED, C_GREEN, C_CYAN]
                group_labels = ["─── Euler (°)"]
                group_starts = [0]

            col_w = (lv_card.w - 28) // max(len(vals), 1)
            for idx, (lbl, val, col) in enumerate(zip(labels, vals, colours)):
                cx = lv_card.x + 14 + idx * col_w
                lbl_s = F["small"].render(lbl, True, C_LABEL)
                val_s = F["mono_b"].render(f"{val:>9.1f}", True, col)
                screen.blit(lbl_s, (cx, lv_card.y + 30))
                screen.blit(val_s, (cx, lv_card.y + 46))

            # Group labels + separators
            for gi, (gl, ga) in enumerate(zip(group_labels, group_starts)):
                gx  = lv_card.x + 14 + ga * col_w
                gs  = F["small"].render(gl, True, C_ACCENT)
                screen.blit(gs, (gx, lv_card.y + 72))
                if gi > 0:
                    sx = gx - 4
                    pygame.draw.line(screen, C_BORDER,
                                     (sx, lv_card.y + 26), (sx, lv_card.y + 95), 1)
        else:
            nd = F["mono"].render("No data yet — waiting for ESP32…", True, C_DIM)
            screen.blit(nd, (lv_card.x + 14, lv_card.y + 48))

        y += lv_h + 10

        # ══════════════════════════════════════
        #  RAW LOG
        # ══════════════════════════════════════
        log_h    = H - y - pad
        log_card = pygame.Rect(pad, y, W - 2*pad, max(log_h, 60))
        draw_rounded_rect(screen, C_PANEL, log_card, border=1, border_color=C_BORDER)

        log_hdr = F["head"].render("RAW DATA LOG  (newest first)   ·   C to clear", True, C_LABEL)
        screen.blit(log_hdr, (log_card.x + 14, log_card.y + 8))

        line_h    = 17
        log_y     = log_card.y + 28
        clip_rect = pygame.Rect(log_card.x+2, log_card.y+26,
                                log_card.w-4, log_card.h-32)
        screen.set_clip(clip_rect)

        for i, raw in enumerate(log_lines):
            if log_y + line_h > log_card.bottom - 20:
                break
            # Alternating row tint
            if i % 2 == 0:
                pygame.draw.rect(screen, (16, 20, 35),
                                 pygame.Rect(log_card.x+2, log_y-1, log_card.w-4, line_h))

            # Index tag
            idx_n  = receiver.packets_rx - i
            idx_s  = F["small"].render(f"#{idx_n:>6}", True, C_DIM)
            screen.blit(idx_s, (log_card.x + 6, log_y + 1))

            # Colour by packet type
            n_parts = len(raw.split(","))
            if n_parts == 9:
                col = C_WHITE
            elif n_parts == 3:
                col = C_CYAN
            else:
                col = C_ORANGE

            txt_s = F["mono"].render(raw[:160], True, col)
            screen.blit(txt_s, (log_card.x + 60, log_y + 1))
            log_y += line_h

        screen.set_clip(None)

        # Legend
        lx = log_card.x + 14
        for tag, col in [("■ 9-val IMU", C_WHITE), ("   ■ 3-val Euler", C_CYAN),
                          ("   ■ Other", C_ORANGE)]:
            ts = F["small"].render(tag, True, col)
            screen.blit(ts, (lx, log_card.bottom - 16))
            lx += ts.get_width()

        pygame.display.flip()
        clock.tick(60)

    receiver.stop()
    pygame.quit()
    sys.exit()


if __name__ == "__main__":
    main()
