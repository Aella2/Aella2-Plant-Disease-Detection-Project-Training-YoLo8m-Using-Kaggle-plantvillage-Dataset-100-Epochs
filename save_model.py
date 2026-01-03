from ultralytics import YOLO

model = YOLO('models/checkpoints/plant_disease_production/weights/best.pt')
model.export(format='onnx')
print("✅ Exported to ONNX for deployment")