from ultralytics import YOLO
import cv2

model = YOLO("model/best.pt")

image = cv2.imread("meter.jpg")

results = model(image)

digits = []

for r in results:
    boxes = r.boxes
    for box in boxes:
        x1,y1,x2,y2 = box.xyxy[0]
        cls = int(box.cls[0])

        digit = model.names[cls]

        digits.append((x1,digit))

        cv2.rectangle(image,(int(x1),int(y1)),(int(x2),int(y2)),(0,255,0),2)
        cv2.putText(image,digit,(int(x1),int(y1)-5),
                    cv2.FONT_HERSHEY_SIMPLEX,1,(0,255,0),2)

digits = sorted(digits, key=lambda x: x[0])

meter_number = "".join([d[1] for d in digits])

print("Meter number:", meter_number)

cv2.imshow("result",image)
cv2.waitKey(0)