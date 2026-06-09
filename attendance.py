import numpy as np
import pandas as pd
from datetime import datetime
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

# Load model
model = load_model("face_model.h5")

# Class names (folder names)
class_names = ["Bhavisha", "Harsha", "Mohana", "Nivetha", "Rahul"]

# Load test image
img = image.load_img("test.jpg", target_size=(100, 100))
img_array = image.img_to_array(img)
img_array = np.expand_dims(img_array, axis=0)
img_array = img_array / 255.0

# Predict
prediction = model.predict(img_array)

predicted_class = np.argmax(prediction)
name = class_names[predicted_class]

print("Recognized Person:", name)

# Attendance
now = datetime.now().strftime("%H:%M:%S")

df = pd.read_csv("Attendance.csv")

new_row = pd.DataFrame({
    "Name": [name],
    "Time": [now]
})

df = pd.concat([df, new_row], ignore_index=True)

df.to_csv("Attendance.csv", index=False)

print(f"{name} attendance marked successfully!")