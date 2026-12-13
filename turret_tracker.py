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
MODELO = "yolov8n-pose.pt"  # versión nano con estimación de pose
CONF_MIN = 0.5              # confianza mínima para aceptar una persona
KP_CONF_MIN = 0.5           # confianza mínima para usar un punto del cuerpo
IMGSZ = 640                 # bajar a 320 si va lento (menos precisión, más fps)
CRITERIO = "area"           # "area": la persona más grande | "centro": la más cercana al centro

# Torso
BAJADA_HOMBROS = 0.5        # si solo se ven los hombros: bajar esta fracción del ancho de hombros
TORSO_TOP = 0.15            # plan B (sin puntos): franja de la caja, medida desde arriba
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

# Índices de los puntos del cuerpo (formato COCO de 17 puntos)
HOMBROS = (5, 6)    # hombro izquierdo, hombro derecho
CADERAS = (11, 12)  # cadera izquierda, cadera derecha


def centro_torso(kxy, kconf, caja):
    """Devuelve (cx, cy, modo) con el centro estimado del torso.

    kxy:   array (17, 2) con las coordenadas de los puntos de una persona
    kconf: array (17,) con la confianza de cada punto (o None)
    caja:  (x1, y1, x2, y2) de la persona
    """
    x1, y1, x2, y2 = caja

    if kconf is not None:
        hombros = [i for i in HOMBROS if kconf[i] > KP_CONF_MIN]
        caderas = [i for i in CADERAS if kconf[i] > KP_CONF_MIN]

        # Caso 1: hay hombros y caderas -> promedio de todos los puntos válidos
        if hombros and caderas:
            puntos = [kxy[i] for i in hombros + caderas]
            cx = sum(p[0] for p in puntos) / len(puntos)
            cy = sum(p[1] for p in puntos) / len(puntos)
            return cx, cy, "hombros+caderas"

        # Caso 2: solo se ven los dos hombros (p. ej. persona sentada detrás de una mesa)
        # -> punto medio de los hombros, bajado una fracción de su ancho para caer en el pecho
        if len(hombros) == 2:
            h1, h2 = kxy[HOMBROS[0]], kxy[HOMBROS[1]]
            ancho = math.hypot(h1[0] - h2[0], h1[1] - h2[1])
            cx = (h1[0] + h2[0]) / 2
            cy = (h1[1] + h2[1]) / 2 + BAJADA_HOMBROS * ancho
            return cx, cy, "solo hombros"

    # Caso 3 (plan B): sin puntos confiables -> proporción de la caja
    alto = y2 - y1
    cx = (x1 + x2) / 2
    cy = y1 + (TORSO_TOP + TORSO_BOT) / 2 * alto
    return cx, cy, "caja"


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

    results = model.predict(frame, conf=CONF_MIN, imgsz=IMGSZ, verbose=False)
    res = results[0]

    personas = []
    if res.boxes is not None and len(res.boxes) > 0:
        xyxy = res.boxes.xyxy.cpu().numpy()
        confs = res.boxes.conf.cpu().numpy()

        # Puntos del cuerpo (pueden no existir si no hubo detecciones)
        kxy_all = res.keypoints.xy.cpu().numpy() if res.keypoints is not None else None
        kconf_all = None
        if res.keypoints is not None and res.keypoints.conf is not None:
            kconf_all = res.keypoints.conf.cpu().numpy()

        for i, ((x1, y1, x2, y2), conf) in enumerate(zip(xyxy, confs)):
            area = max(0, x2 - x1) * max(0, y2 - y1)
            dist_centro = math.hypot((x1 + x2) / 2 - centro_x, (y1 + y2) / 2 - centro_y)
            personas.append({
                "idx": i,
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

        i = objetivo["idx"]
        x1, y1, x2, y2 = objetivo["bbox"]

        kxy = kxy_all[i] if kxy_all is not None else None
        kconf = kconf_all[i] if kconf_all is not None else None
        if kxy is None:
            cx, cy, modo = (x1 + x2) / 2, y1 + (TORSO_TOP + TORSO_BOT) / 2 * (y2 - y1), "caja"
        else:
            cx, cy, modo = centro_torso(kxy, kconf, (x1, y1, x2, y2))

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

        # Dibujo: persona (verde), puntos usados (amarillo) y punto objetivo (rojo)
        cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
        if kxy is not None and kconf is not None:
            for j in HOMBROS + CADERAS:
                if kconf[j] > KP_CONF_MIN:
                    cv2.circle(frame, (int(kxy[j][0]), int(kxy[j][1])), 5, (0, 255, 255), -1)
        cv2.circle(frame, (int(cx_suave), int(cy_suave)), 6, (0, 0, 255), -1)
        cv2.putText(frame, f"pan: {msg[0]}  tilt: {msg[1]}  [{modo}]",
                    (int(x1), max(20, int(y1) - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        print(f"pan: {msg[0]}  tilt: {msg[1]}  modo: {modo}")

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