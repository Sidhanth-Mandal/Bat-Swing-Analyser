import pygame
from pygame.locals import *
from OpenGL.GL import *
from OpenGL.GLU import *
import serial
import numpy as np

PORT = "COM6"   # change
BAUD = 115200

ser = serial.Serial(PORT, BAUD, timeout=1)

vertices = (
    (1, -1, -1),
    (1, 1, -1),
    (-1, 1, -1),
    (-1, -1, -1),
    (1, -1, 1),
    (1, 1, 1),
    (-1, -1, 1),
    (-1, 1, 1)
)

edges = (
    (0,1),(0,3),(0,4),
    (2,1),(2,3),(2,7),
    (6,3),(6,4),(6,7),
    (5,1),(5,4),(5,7)
)

surfaces = (
    (0,1,2,3),
    (3,2,7,6),
    (6,7,5,4),
    (4,5,1,0),
    (1,5,7,2),
    (4,0,3,6)
)

colors = (
    (1,0,0),
    (0,1,0),
    (0,0,1),
    (1,1,0),
    (1,0,1),
    (0,1,1),
)

def Cube():
    glBegin(GL_QUADS)
    for surface in range(len(surfaces)):
        glColor3fv(colors[surface])
        for vertex in surfaces[surface]:
            glVertex3fv(vertices[vertex])
    glEnd()

    glColor3f(0,0,0)
    glBegin(GL_LINES)
    for edge in edges:
        for vertex in edge:
            glVertex3fv(vertices[vertex])
    glEnd()


pygame.init()
display = (800,600)
pygame.display.set_mode(display, DOUBLEBUF|OPENGL)

gluPerspective(45, (display[0]/display[1]), 0.1, 50.0)
glTranslatef(0.0,0.0, -5)

while True:

    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            pygame.quit()
            quit()

    if ser.in_waiting:
        line = ser.readline().decode(errors='ignore').strip()

        if "," in line:
            try:
                roll, pitch, yaw = map(float, line.split(","))
            except:
                continue

            glLoadIdentity()
            gluPerspective(45, (display[0]/display[1]), 0.1, 50.0)
            glTranslatef(0.0,0.0,-5)

            # apply rotations
            glRotatef(yaw, 0, 0, 1)
            glRotatef(pitch, 1, 0, 0)
            glRotatef(roll, 0, 1, 0)

    glClear(GL_COLOR_BUFFER_BIT|GL_DEPTH_BUFFER_BIT)
    glEnable(GL_DEPTH_TEST)

    Cube()

    pygame.display.flip()
    pygame.time.wait(10)