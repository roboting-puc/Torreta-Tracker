import time
import cv2
import numpy as np
import serial

# ====================== CONFIGURACIÓN (ajustar aquí) ======================
# Serial
PORTA = 'COM3'        # Windows: COMx | Linux: /dev/ttyACM0 | Mac: /dev/cu.usbmodem...
BAUD = 115200

# Detección (HSV, azul claro)
LOWER = np.array([90, 50, 50])
UPPER = np.array([130, 255, 255])
AREA_MIN = 1500

# Control
ALPHA = 0.3           # suavizado: menor = más estable y más lento
KP = 2                # ganancia proporcional (grados por frame, por unidad de error)
ZONA_MORTA = 0.05     # un error normalizado menor que esto se trata como cero
SENTIDO_PAN = 1       # cambiar a -1 si la torreta gira hacia el lado equivocado
SENTIDO_TILT = 1      # ídem para el tilt

# Límites de los servos (reducir según el alcance mecánico real)
PAN_MIN, PAN_MAX = 0, 180
TILT_MIN, TILT_MAX = 0, 180
# =========================================================================

# Serial: si no hay Arduino, funciona en modo simulación
try:
    arduino = serial.Serial(PORTA, BAUD, timeout=0.1)
    time.sleep(2)  # el Arduino se reinicia al abrir el puerto serial
    print(f"Arduino conectado en {PORTA}")
except serial.SerialException:
    arduino = None
    print("Arduino no encontrado: modo simulación")

cap = cv2.VideoCapture(0)
kernel = np.ones((5, 5), np.uint8)

cx_suave = None
cy_suave = None
angulo_pan = 90
angulo_tilt = 90
ultimo_enviado = None

while True:
    ret, frame = cap.read()
    if not ret:
        break

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    mask = cv2.inRange(hsv, LOWER, UPPER)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)   # elimina ruido (puntos sueltos)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)  # rellena huecos dentro de la camisa

    contornos, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    altura, largura = frame.shape[:2]
    centro_x = largura // 2
    centro_y = altura // 2

    detectou = False
    if contornos:
        c = max(contornos, key=cv2.contourArea)  # se queda con el contorno más grande
        if cv2.contourArea(c) > AREA_MIN:
            detectou = True

            x, y, w, h = cv2.boundingRect(c)
            cx = x + w // 2
            cy = y + h // 2

            # Suavizado exponencial de la posición
            if cx_suave is None:
                cx_suave, cy_suave = cx, cy
            else:
                cx_suave = ALPHA * cx + (1 - ALPHA) * cx_suave
                cy_suave = ALPHA * cy + (1 - ALPHA) * cy_suave

            # Error respecto al centro de la imagen, normalizado entre -1 y 1
            erro_x_norm = (cx_suave - centro_x) / (largura / 2)
            erro_y_norm = (cy_suave - centro_y) / (altura / 2)

            # Zona muerta: ignora errores muy pequeños
            if abs(erro_x_norm) < ZONA_MORTA:
                erro_x_norm = 0
            if abs(erro_y_norm) < ZONA_MORTA:
                erro_y_norm = 0

            # Control proporcional incremental, con saturación en los límites
            angulo_pan = max(PAN_MIN, min(angulo_pan + SENTIDO_PAN * KP * erro_x_norm, PAN_MAX))
            angulo_tilt = max(TILT_MIN, min(angulo_tilt + SENTIDO_TILT * KP * erro_y_norm, TILT_MAX))

            # Envía solo cuando los valores enteros cambiaron
            msg = (int(angulo_pan), int(angulo_tilt))
            if msg != ultimo_enviado:
                if arduino:
                    arduino.write(f"{msg[0]},{msg[1]}\n".encode())
                ultimo_enviado = msg

            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.circle(frame, (int(cx_suave), int(cy_suave)), 6, (0, 0, 255), -1)
            cv2.putText(frame, f"pan: {msg[0]}  tilt: {msg[1]}", (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

            print(f"pan: {msg[0]}  tilt: {msg[1]}")

    # Si no hay objetivo, reinicia el filtro para que el punto no "viaje" desde la posición anterior
    if not detectou:
        cx_suave = None
        cy_suave = None

    # Cruz en el centro de la imagen (la referencia del control)
    cv2.drawMarker(frame, (centro_x, centro_y), (255, 255, 0), cv2.MARKER_CROSS, 20, 2)

    cv2.imshow('frame', frame)
    cv2.imshow('mask', cv2.bitwise_and(frame, frame, mask=mask))

    if cv2.waitKey(1) == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
if arduino:
    arduino.close()