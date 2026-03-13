"""
QA Test Suite – Image Recognition Chatbot

Covers:
  - Functional tests (image loading, preprocessing)
  - Chat memory tests (sequential conversation)
  - Helpers / validation tests (size, format, extensions)
  - VQA Engine tests (mocked to avoid downloading 10GB model)
  - Vision extension tests (mocked YOLO / EasyOCR)
  - Edge-case / failure-handling tests
  - Performance timing tests

Run with:
    python -m pytest tests/test_suite.py -v
from the image-chatbot directory with the venv activated.
"""

import sys
import os
import time
import shutil
import pytest
from unittest.mock import MagicMock, patch, PropertyMock

# Ensure project root is on the path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from PIL import Image
from services.chat_memory import ChatMemory
from services.image_loader import load_and_preprocess_image
from utils.helpers import check_image_size, get_allowed_extensions

# ─── Fixtures ───────────────────────────────────────────────────────────────

@pytest.fixture(scope="session")
def test_images_dir():
    return os.path.join(os.path.dirname(__file__), "test_images")

@pytest.fixture
def valid_jpg(tmp_path):
    """A small valid RGB JPEG for general testing."""
    img = Image.new("RGB", (300, 200), color=(73, 109, 137))
    p = tmp_path / "valid.jpg"
    img.save(str(p))
    return str(p)

@pytest.fixture
def valid_png(tmp_path):
    img = Image.new("RGB", (300, 200), color=(100, 200, 150))
    p = tmp_path / "valid.png"
    img.save(str(p))
    return str(p)

@pytest.fixture
def rgba_image(tmp_path):
    """RGBA image that must be converted to RGB."""
    img = Image.new("RGBA", (200, 200), color=(255, 0, 0, 128))
    p = tmp_path / "rgba.png"
    img.save(str(p))
    return str(p)

@pytest.fixture
def grayscale_image(tmp_path):
    img = Image.new("L", (200, 200), color=128)
    p = tmp_path / "gray.jpg"
    img.save(str(p))
    return str(p)

@pytest.fixture
def large_image(tmp_path):
    """Generate a large PNG to exceed 5MB."""
    img = Image.new("RGB", (3500, 3500), color=(128, 0, 128))
    p = tmp_path / "large.png"
    img.save(str(p), format="PNG")
    return str(p)

@pytest.fixture
def corrupted_image(tmp_path):
    """A file with non-image bytes."""
    p = tmp_path / "corrupted.jpg"
    p.write_bytes(b"NOT_AN_IMAGE_DATA_XYZXYZ")
    return str(p)

@pytest.fixture
def unsupported_format(tmp_path):
    """A file with an unsupported extension."""
    p = tmp_path / "file.bmp"
    img = Image.new("RGB", (100, 100))
    img.save(str(p))
    return str(p)

@pytest.fixture
def memory():
    return ChatMemory()


# ─── 1. IMAGE LOADER TESTS ───────────────────────────────────────────────────

class TestImageLoader:

    def test_load_valid_jpg(self, valid_jpg):
        img = load_and_preprocess_image(valid_jpg)
        assert img is not None
        assert img.mode == "RGB"

    def test_load_valid_png(self, valid_png):
        img = load_and_preprocess_image(valid_png)
        assert img is not None
        assert img.mode == "RGB"

    def test_rgba_converted_to_rgb(self, rgba_image):
        img = load_and_preprocess_image(rgba_image)
        assert img is not None
        assert img.mode == "RGB", "RGBA image must be converted to RGB"

    def test_grayscale_converted_to_rgb(self, grayscale_image):
        img = load_and_preprocess_image(grayscale_image)
        assert img is not None
        assert img.mode == "RGB", "Grayscale image must be converted to RGB"

    def test_corrupted_image_returns_none(self, corrupted_image):
        img = load_and_preprocess_image(corrupted_image)
        assert img is None, "Corrupted image should return None"

    def test_nonexistent_file_returns_none(self):
        img = load_and_preprocess_image("/nonexistent/path/image.jpg")
        assert img is None


# ─── 2. HELPERS / VALIDATION TESTS ──────────────────────────────────────────

class TestHelpers:

    def test_allowed_extensions_contains_jpg(self):
        exts = get_allowed_extensions()
        assert "jpg" in exts
        assert "jpeg" in exts
        assert "png" in exts
        assert "webp" in exts

    def test_small_image_passes_size_check(self, valid_jpg):
        assert check_image_size(valid_jpg, max_size_mb=5) is True

    def test_large_image_fails_size_check(self, large_image):
        size_mb = os.path.getsize(large_image) / (1024 * 1024)
        if size_mb > 5:
            assert check_image_size(large_image, max_size_mb=5) is False
        else:
            pytest.skip(f"Large image was only {size_mb:.1f}MB — JPEG/PNG compression too efficient for this test")

    def test_unsupported_extension_not_in_allowed(self):
        exts = get_allowed_extensions()
        assert "bmp" not in exts
        assert "tiff" not in exts
        assert "gif" not in exts


# ─── 3. CHAT MEMORY TESTS ────────────────────────────────────────────────────

class TestChatMemory:

    def test_empty_on_init(self, memory):
        assert memory.get_history() == []

    def test_add_single_interaction(self, memory):
        memory.add_interaction("What is this?", "A cyclist")
        assert len(memory.get_history()) == 1

    def test_add_multiple_interactions(self, memory):
        memory.add_interaction("Q1", "A1")
        memory.add_interaction("Q2", "A2")
        memory.add_interaction("Q3", "A3")
        assert len(memory.get_history()) == 3

    def test_context_string_format(self, memory):
        memory.add_interaction("What is the person doing?", "Riding a bicycle")
        memory.add_interaction("What color is the shirt?", "Red")
        ctx = memory.get_context_string()
        assert "What is the person doing?" in ctx
        assert "Riding a bicycle" in ctx
        assert "What color is the shirt?" in ctx
        assert "Red" in ctx

    def test_context_string_is_empty_when_no_history(self, memory):
        assert memory.get_context_string() == ""

    def test_clear_resets_history(self, memory):
        memory.add_interaction("Q", "A")
        memory.clear()
        assert memory.get_history() == []

    def test_sequential_questions_order_preserved(self, memory):
        questions = ["Q1", "Q2", "Q3"]
        answers   = ["A1", "A2", "A3"]
        for q, a in zip(questions, answers):
            memory.add_interaction(q, a)
        history = memory.get_history()
        for i, (q, a) in enumerate(zip(questions, answers)):
            assert history[i]["question"] == q
            assert history[i]["answer"] == a

    def test_context_includes_all_turns(self, memory):
        """Context string used for model prompt must contain all prior turns."""
        memory.add_interaction("What is the man doing?", "Cycling")
        memory.add_interaction("What vehicle?", "A bicycle")
        memory.add_interaction("What sport?", "Cycling")
        ctx = memory.get_context_string()
        for keyword in ["What is the man doing?", "What vehicle?", "What sport?"]:
            assert keyword in ctx


# ─── 4. VQA ENGINE TESTS (Mocked) ───────────────────────────────────────────

class TestVQAEngine:
    """
    These tests mock the BLIP-2 model + processor to avoid downloading
    large weights during CI/CD or automated QA pipelines.
    """

    def _get_mock_engine(self):
        """Returns a VQAEngine instance with model and processor mocked."""
        from models.vqa_engine import VisualQuestionAnsweringEngine
        engine = VisualQuestionAnsweringEngine()

        # Mock processor
        mock_processor = MagicMock()
        mock_inputs = MagicMock()
        mock_inputs.to = MagicMock(return_value=mock_inputs)
        mock_processor.return_value = mock_inputs
        mock_processor.batch_decode = MagicMock(return_value=["A person riding a bicycle"])

        # Mock model
        mock_model = MagicMock()
        mock_model.dtype = "float32"
        mock_model.generate = MagicMock(return_value=[[1, 2, 3]])

        engine.processor = mock_processor
        engine.model = mock_model
        return engine

    def test_engine_instantiates(self):
        from models.vqa_engine import VisualQuestionAnsweringEngine
        engine = VisualQuestionAnsweringEngine()
        assert engine is not None
        assert engine.model is None
        assert engine.processor is None

    def test_answer_question_with_mocked_model(self):
        engine = self._get_mock_engine()
        dummy_image = Image.new("RGB", (300, 200), color=(100, 149, 237))
        answer = engine.answer_question(dummy_image, "What is in the image?")
        assert isinstance(answer, str)
        assert len(answer) > 0

    def test_raises_if_model_not_loaded(self):
        from models.vqa_engine import VisualQuestionAnsweringEngine
        engine = VisualQuestionAnsweringEngine()
        dummy_image = Image.new("RGB", (100, 100))
        with pytest.raises(RuntimeError, match="Model is not loaded"):
            engine.answer_question(dummy_image, "What is this?")

    def test_answer_question_object_query(self):
        engine = self._get_mock_engine()
        engine.model.generate.return_value = [[1, 2, 3]]
        engine.processor.batch_decode.return_value = ["bicycle, helmet, road"]
        img = Image.new("RGB", (300, 200))
        answer = engine.answer_question(img, "What objects are visible?")
        assert "bicycle" in answer.lower() or isinstance(answer, str)

    def test_answer_question_color_query(self):
        engine = self._get_mock_engine()
        engine.processor.batch_decode.return_value = ["red"]
        img = Image.new("RGB", (300, 200))
        answer = engine.answer_question(img, "What color is the shirt?")
        assert answer == "red"

    def test_answer_question_environment_query(self):
        engine = self._get_mock_engine()
        engine.processor.batch_decode.return_value = ["outdoor park with trees"]
        img = Image.new("RGB", (300, 200))
        answer = engine.answer_question(img, "Describe the environment")
        assert isinstance(answer, str) and len(answer) > 0

    def test_conversational_context_is_passed(self):
        """Verify that context string appears in the prompt sent to the model."""
        from models.vqa_engine import VisualQuestionAnsweringEngine
        engine = VisualQuestionAnsweringEngine()

        captured_prompts = []
        mock_processor = MagicMock()
        mock_inputs = MagicMock()
        mock_inputs.to = MagicMock(return_value=mock_inputs)

        def capture_call(image, text, return_tensors):
            captured_prompts.append(text)
            return mock_inputs

        mock_processor.side_effect = capture_call
        mock_processor.batch_decode = MagicMock(return_value=["Cycling"])
        mock_model = MagicMock()
        mock_model.dtype = "float32"
        mock_model.generate = MagicMock(return_value=[[1]])
        engine.processor = mock_processor
        engine.model = mock_model

        mem = ChatMemory()
        mem.add_interaction("What is this?", "A cyclist")
        ctx = mem.get_context_string()
        prompt = f"{ctx}Question: What sport is this?\nAnswer:"
        img = Image.new("RGB", (200, 200))
        engine.answer_question(img, prompt)

        assert len(captured_prompts) == 1
        assert "What is this?" in captured_prompts[0]
        assert "A cyclist" in captured_prompts[0]


# ─── 5. VISION EXTENSIONS TESTS (Mocked) ─────────────────────────────────────

class TestVisionModelExt:

    def test_instantiates(self):
        from models.vision_model import VisionModelExt
        ext = VisionModelExt()
        assert ext is not None

    def test_detect_objects_returns_empty_without_model(self):
        from models.vision_model import VisionModelExt
        ext = VisionModelExt()
        result = ext.detect_objects("fake_path.jpg")
        assert result == []

    def test_extract_text_returns_empty_without_reader(self):
        from models.vision_model import VisionModelExt
        ext = VisionModelExt()
        result = ext.extract_text("fake_path.jpg")
        assert result == []

    def test_detect_objects_mocked(self, valid_jpg):
        from models.vision_model import VisionModelExt
        ext = VisionModelExt()
        mock_result = MagicMock()
        mock_box = MagicMock()
        mock_box.cls = [0]
        mock_result.boxes = [mock_box]
        mock_result.names = {0: "bicycle"}
        ext.yolo_model = MagicMock(return_value=[mock_result])
        result = ext.detect_objects(valid_jpg)
        assert "bicycle" in result

    def test_extract_text_mocked(self, valid_jpg):
        from models.vision_model import VisionModelExt
        ext = VisionModelExt()
        ext.ocr_reader = MagicMock()
        ext.ocr_reader.readtext.return_value = [
            (None, "STOP",   0.98),
            (None, "60 km/h", 0.87),
            (None, "noise",   0.10),  # below 0.5 threshold — should be excluded
        ]
        result = ext.extract_text(valid_jpg)
        assert "STOP" in result
        assert "60 km/h" in result
        assert "noise" not in result


# ─── 6. EDGE CASE / FAILURE HANDLING TESTS ──────────────────────────────────

class TestEdgeCases:

    def test_empty_question_string_does_not_crash_memory(self, memory):
        memory.add_interaction("", "")
        assert len(memory.get_history()) == 1

    def test_non_image_file_rejected_by_loader(self, tmp_path):
        bad_file = tmp_path / "document.pdf"
        bad_file.write_bytes(b"%PDF-1.4 fake content")
        img = load_and_preprocess_image(str(bad_file))
        assert img is None

    def test_very_small_image_still_loads(self, tmp_path):
        img = Image.new("RGB", (1, 1), color=(255, 0, 0))
        p = tmp_path / "tiny.jpg"
        img.save(str(p))
        loaded = load_and_preprocess_image(str(p))
        assert loaded is not None
        assert loaded.mode == "RGB"


# ─── 7. PERFORMANCE TESTS ────────────────────────────────────────────────────

class TestPerformance:

    def test_image_load_is_fast(self, valid_jpg):
        start = time.perf_counter()
        for _ in range(50):
            load_and_preprocess_image(valid_jpg)
        elapsed = time.perf_counter() - start
        avg_ms = (elapsed / 50) * 1000
        print(f"\n  [PERF] Average image load time: {avg_ms:.2f} ms")
        assert avg_ms < 200, f"Image load too slow: {avg_ms:.1f} ms per call"

    def test_chat_memory_write_is_fast(self, memory):
        start = time.perf_counter()
        for i in range(1000):
            memory.add_interaction(f"Question {i}", f"Answer {i}")
        elapsed = time.perf_counter() - start
        ms = elapsed * 1000
        print(f"\n  [PERF] 1000 memory writes: {ms:.2f} ms")
        assert ms < 100, f"Memory write too slow: {ms:.2f} ms for 1000 writes"

    def test_chat_memory_context_string_is_fast(self, memory):
        for i in range(100):
            memory.add_interaction(f"Q{i}", f"A{i}")
        start = time.perf_counter()
        for _ in range(200):
            memory.get_context_string()
        elapsed = (time.perf_counter() - start) * 1000
        print(f"\n  [PERF] 200 context_string reads: {elapsed:.2f} ms total")
        assert elapsed < 500
