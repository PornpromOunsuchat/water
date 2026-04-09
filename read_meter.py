from ultralytics import YOLO
import cv2
import os

# load trained model
model = YOLO("model/best.pt")

image_folder = "images"

for filename in os.listdir(image_folder):

    if filename.endswith(".jpg") or filename.endswith(".png"):

        path = os.path.join(image_folder, filename)

        img = cv2.imread(path)

        results = model(img)

        digits = []

        for r in results:
            for box in r.boxes:

                x1,y1,x2,y2 = box.xyxy[0]

                cls = int(box.cls[0])
                digit = model.names[cls]

                digits.append((x1,digit))

                cv2.rectangle(img,(int(x1),int(y1)),(int(x2),int(y2)),(0,255,0),2)
                cv2.putText(img,digit,(int(x1),int(y1)-5),
                            cv2.FONT_HERSHEY_SIMPLEX,1,(0,255,0),2)

        # sort digits left → right
        digits = sorted(digits, key=lambda x: x[0])

        meter_number = "".join([d[1] for d in digits])

        print(filename,"→",meter_number)

        cv2.imshow("result",img)
        cv2.waitKey(0)

cv2.destroyAllWindows()