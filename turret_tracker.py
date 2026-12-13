import time
import math
import cv2
import serial
from ultralytics import YOLO

# ====================== CONFIGURACIÓN (ajustar aquí) ======================
# Serial
PORTA = 'COM3'        # Windows: COMx | Linux: /dev/ttyACM0 | Mac: /dev/cu.usbmodem...
BAUD = 115200

# Detección
MODELO = "yolov8n.pt"  # versión nano: la más liviana
CONF_MIN = 0.5         # confianza mínima para aceptar una persona
IMGSZ = 640            # bajar a 320 si va lento (menos precisión, más fps)
CRITERIO = "area"      # "area": la persona más grande | "centro": la más cercana al centro

# Torso: franja de la caja de la persona, medida desde arriba (0 = cabeza, 1 = pies)
TORSO_TOP = 0.25
TORSO_BOT = 0.50

# Control
ALPHA = 0.3            # suavizado: menor = más estable y más lento
KP = 2                 # ganancia proporcional; con YOLO conviene probar un valor menor
ZONA_MORTA = 0.05      # error normalizado menor que esto se trata como cero
SENTIDO_PAN = 1        # cambiar a -1 si la torreta gira hacia el lado equivocado
SENTIDO_TILT = 1       # ídem para el tilt

# Límites de los servos (reducir según el alcance mecánico real)
PAN_MIN, PAN_MAX = 0, 180
TILT_MIN, TILT_MAX = 0, 180
# =========================================================================

model = YOLO(MODELO)

# Serial: si no hay Arduino, funciona en modo simulación
try:
    arduino = serial.Serial(PORTA, BAUD, timeout=0.1)
    time.sleep(2)  # el Arduino se reinicia al abrir el puerto serial
    print(f"Arduino conectado en {PORTA}")
except serial.SerialException:
    arduino = None
    print("Arduino no encontrado: modo simulación")

cap = cv2.VideoCapture(0)

cx_suave = None
cy_suave = None
angulo_pan = 90
angulo_tilt = 90
ultimo_enviado = None

while True:
    ret, frame = cap.read()
    if not ret:
        break

    altura, largura = frame.shape[:2]
    centro_x = largura // 2
    centro_y = altura // 2

    # Solo personas (clase 0 de COCO)
    results = model.predict(frame, classes=[0], conf=CONF_MIN, imgsz=IMGSZ, verbose=False)

    personas = []
    boxes = results[0].boxes
    if boxes is not None and len(boxes) > 0:
        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()

        for (x1, y1, x2, y2), conf in zip(xyxy, confs):
            area = max(0, x2 - x1) * max(0, y2 - y1)
            cx_caja = (x1 + x2) / 2
            cy_caja = (y1 + y2) / 2
            dist_centro = math.hypot(cx_caja - centro_x, cy_caja - centro_y)
            personas.append({
                "bbox": (x1, y1, x2, y2),
                "conf": float(conf),
                "area": area,
                "dist_centro": dist_centro,
            })

    detectou = False
    if personas:
        detectou = True

        # Elegir la persona objetivo según el criterio configurado
        if CRITERIO == "area":
            objetivo = max(personas, key=lambda p: p["area"])
        else:
            objetivo = min(personas, key=lambda p: p["dist_centro"])

        x1, y1, x2, y2 = objetivo["bbox"]

        # Torso: franja de la caja entre TORSO_TOP y TORSO_BOT de la altura
        alto_caja = y2 - y1
        ty1 = y1 + TORSO_TOP * alto_caja
        ty2 = y1 + TORSO_BOT * alto_caja
        cx = (x1 + x2) / 2
        cy = (ty1 + ty2) / 2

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

        # Dibujo: persona (verde), torso (amarillo) y punto objetivo (rojo)
        cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
        cv2.rectangle(frame, (int(x1), int(ty1)), (int(x2), int(ty2)), (0, 255, 255), 2)
        cv2.circle(frame, (int(cx_suave), int(cy_suave)), 6, (0, 0, 255), -1)
        cv2.putText(frame, f"pan: {msg[0]}  tilt: {msg[1]}  conf: {objetivo['conf']:.2f}",
                    (int(x1), max(20, int(y1) - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        print(f"pan: {msg[0]}  tilt: {msg[1]}")

    # Si no hay objetivo, reinicia el filtro para que el punto no "viaje" desde la posición anterior
    if not detectou:
        cx_suave = None
        cy_suave = None

    # Cruz en el centro de la imagen (la referencia del control)
    cv2.drawMarker(frame, (centro_x, centro_y), (255, 255, 0), cv2.MARKER_CROSS, 20, 2)

    cv2.imshow('frame', frame)

    if cv2.waitKey(1) == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
if arduino:
    arduino.close()