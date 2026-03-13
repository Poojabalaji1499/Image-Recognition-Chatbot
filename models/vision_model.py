try:
    from easyocr import Reader
    import numpy as np
    EASYOCR_AVAILABLE = True
except ImportError:
    EASYOCR_AVAILABLE = False
    
try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False

class VisionModelExt:
    """Optional extensions for text/object detection to assist VQA."""
    
    def __init__(self):
        self.yolo_model = None
        self.ocr_reader = None

    def load_object_detection(self, model_name="yolov8n.pt"):
        if YOLO_AVAILABLE:
            try:
                self.yolo_model = YOLO(model_name)
                print(f"Loaded YOLO model: {model_name}")
            except Exception as e:
                print(f"Failed to load YOLO: {e}")
        else:
            print("ultralytics not installed. Object detection disabled.")

    def load_ocr(self):
        if EASYOCR_AVAILABLE:
            try:
                # English is default
                self.ocr_reader = Reader(['en'])
                print("Loaded EasyOCR reader")
            except Exception as e:
                print(f"Failed to load EasyOCR: {e}")
        else:
            print("easyocr not installed. OCR disabled.")

    def detect_objects(self, image_path):
        """Returns a list of detected object names."""
        if not self.yolo_model:
            return []
            
        try:
            results = self.yolo_model(image_path)
            detected_classes = []
            for result in results:
                for box in result.boxes:
                    cls_id = int(box.cls[0])
                    cls_name = result.names[cls_id]
                    detected_classes.append(cls_name)
            return list(set(detected_classes))
        except Exception as e:
            print(f"Object detection error: {e}")
            return []

    def extract_text(self, image_path):
        """Returns text extracted from the image."""
        if not self.ocr_reader:
            return []
            
        try:
            results = self.ocr_reader.readtext(image_path)
            extracted_text = [text for (bbox, text, prob) in results if prob > 0.5]
            return extracted_text
        except Exception as e:
            print(f"OCR error: {e}")
            return []
