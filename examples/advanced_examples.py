"""
Advanced Examples cho UniViT Library

Các ví dụ nâng cao: Video stream, Distributed inference, API server.

Chạy: python examples/advanced_examples.py
"""

import os
import gc
import time
from pathlib import Path
from PIL import Image
import numpy as np

import torch
import torch.multiprocessing as mp
from univit import (
    FasterViTAdapter,
    RadioAdapter,
    setup_logger,
    cleanup_memory,
    DistributedManager,
)


def create_test_image(path: str = "test_image.jpg", size: tuple = (224, 224)):
    """Tạo ảnh test"""
    if not Path(path).exists():
        img_array = np.random.randint(0, 255, (*size, 3), dtype=np.uint8)
        Image.fromarray(img_array).save(path)
    return path


def example_1_video_stream_simulation():
    """
    Ví dụ 1: Video Stream Simulation (CCTV)

    Mục tiêu: Simulate real-time video processing cho surveillance
    """
    print("\n" + "=" * 60)
    print("EXAMPLE 1: Video Stream Simulation (CCTV)")
    print("=" * 60)

    logger = setup_logger(level="INFO")
    test_image = create_test_image()

    try:
        # Load model
        model = FasterViTAdapter("faster_vit_0_224")
        model.load()

        # Simulate video frames
        num_frames = 30
        logger.info(f"Simulating {num_frames} frames from CCTV stream...")

        frame_times = []
        fire_detected = 0
        normal_frames = 0

        for i in range(num_frames):
            # Generate frame (simulated)
            frame = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)

            # Process frame
            start = time.perf_counter()
            result = model.predict(frame, verbose=False)
            elapsed = time.perf_counter() - start

            frame_times.append(elapsed)

            # Simple detection logic (simulated)
            pred_class = result["predictions"][0][0]
            if pred_class in [804, 805, 806]:  # Some fire-related classes in ImageNet
                fire_detected += 1
            else:
                normal_frames += 1

        # Calculate FPS
        avg_time = sum(frame_times) / len(frame_times)
        fps = 1.0 / avg_time if avg_time > 0 else 0

        logger.info(f"✓ Processed {num_frames} frames")
        logger.info(f"  Average time/frame: {avg_time*1000:.2f}ms")
        logger.info(f"  FPS: {fps:.1f}")
        logger.info(f"  Fire detected: {fire_detected}")
        logger.info(f"  Normal: {normal_frames}")

        print(f"\n✓ Video stream simulation complete")
        print(f"  Frames: {num_frames}")
        print(f"  FPS: {fps:.1f}")
        print(f"  Avg latency: {avg_time*1000:.2f}ms")

        if fps >= 30:
            print(f"  ✓ Real-time capable (>= 30 FPS)")
        else:
            print(f"  ⚠ Optimization needed for real-time")

    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
    finally:
        cleanup()
        gc.collect()


def example_2_distributed_inference():
    """
    Ví dụ 2: Distributed Inference Simulation

    Mục tiêu: Simulate multi-GPU distributed inference
    """
    print("\n" + "=" * 60)
    print("EXAMPLE 2: Distributed Inference Simulation")
    print("=" * 60)

    logger = setup_logger(level="INFO")
    test_images = [create_test_image() for _ in range(4)]

    try:
        # Check GPU availability
        num_gpus = torch.cuda.device_count()
        logger.info(f"Available GPUs: {num_gpus}")

        if num_gpus < 1:
            print("⚠ No GPU available. Simulating distributed logic...")
            num_gpus = 2  # Simulate for demo

        # Simulate distributed processing
        print(f"\nSimulating distributed inference on {num_gpus} workers...")

        results = []
        for rank in range(num_gpus):
            # Simulate worker processing
            logger.info(f"Worker {rank}: Processing batch...")
            model = FasterViTAdapter("faster_vit_0_224")
            model.load()

            batch_start = rank * 2
            batch_end = min(batch_start + 2, len(test_images))
            batch = test_images[batch_start:batch_end]

            worker_results = model.predict_batch(batch, batch_size=2, verbose=False)

            for i, res in enumerate(worker_results):
                results.append({
                    "worker": rank,
                    "frame": batch_start + i,
                    "class": res["predictions"][0][0],
                    "confidence": res["probabilities"][0][0],
                })

            logger.info(f"Worker {rank}: Processed {len(worker_results)} frames")
            del model
            cleanup()

        print(f"\n✓ Distributed inference simulation complete")
        print(f"  Workers: {num_gpus}")
        print(f"  Total frames: {len(results)}")

        for res in results[:4]:
            print(f"    Frame {res['frame']}: Worker {res['worker']}, Class {res['class']}")

    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()


def example_3_api_server_generator():
    """
    Ví dụ 3: Generate FastAPI Server

    Mục tiêu: Tạo API server code cho deployment
    """
    print("\n" + "=" * 60)
    print("EXAMPLE 3: FastAPI Server Generator")
    print("=" * 60)

    logger = setup_logger(level="INFO")

    try:
        # Generate FastAPI server code
        server_code = '''"""
FastAPI Server cho UniViT Model Deployment
Generated by UniViT Library

Chạy: uvicorn server:app --reload --host 0.0.0.0 --port 8000
"""

import os
import io
from pathlib import Path
from typing import List, Optional
from contextlib import asynccontextmanager

import numpy as np
from PIL import Image
from fastapi import FastAPI, UploadFile, File, Query, HTTPException
from pydantic import BaseModel

# Import UniViT
from univit import FasterViTAdapter, ModelConfig, register_model


# Global model instance
model = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model on startup"""
    global model
    print("Loading UniViT model...")
    model = FasterViTAdapter("faster_vit_0_224")
    model.load()
    print("Model loaded successfully")
    yield
    # Cleanup
    model.cleanup()


app = FastAPI(
    title="UniViT API",
    description="Unified Vision Transformer Inference API",
    version="1.0.0",
    lifespan=lifespan,
)


class PredictionResponse(BaseModel):
    """Prediction response model"""
    class_id: int
    class_name: Optional[str] = None
    confidence: float
    inference_time_ms: float


class BatchPredictionResponse(BaseModel):
    """Batch prediction response"""
    results: List[PredictionResponse]
    total_time_ms: float
    avg_time_per_image_ms: float


class HealthResponse(BaseModel):
    """Health check response"""
    status: str
    model_loaded: bool
    device: str


@app.get("/", tags=["Info"])
async def root():
    """API info"""
    return {
        "name": "UniViT API",
        "version": "1.0.0",
        "endpoints": ["/predict", "/predict/batch", "/health"],
    }


@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check():
    """Health check endpoint"""
    global model
    return HealthResponse(
        status="healthy" if model is not None else "loading",
        model_loaded=model is not None and model._is_loaded,
        device=str(model.device) if model else "unknown",
    )


@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
async def predict(
    file: UploadFile = File(...),
    imgsz: int = Query(default=224, ge=64, le=2048),
):
    """
    Predict single image

    - **file**: Image file to predict
    - **imgsz**: Image size for inference (default: 224)
    """
    global model

    if model is None or not model._is_loaded:
        raise HTTPException(status_code=503, detail="Model not loaded")

    try:
        # Read and process image
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert("RGB")

        # Predict
        result = model.predict(image, imgsz=imgsz, verbose=False)

        return PredictionResponse(
            class_id=int(result["predictions"][0][0]),
            confidence=float(result["probabilities"][0][0]),
            inference_time_ms=result["inference_time_ms"],
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/predict/batch", response_model=BatchPredictionResponse, tags=["Prediction"])
async def predict_batch(
    files: List[UploadFile] = File(...),
    imgsz: int = Query(default=224, ge=64, le=2048),
    batch_size: int = Query(default=8, ge=1, le=32),
):
    """
    Predict multiple images

    - **files**: List of image files to predict
    - **imgsz**: Image size for inference
    - **batch_size**: Batch processing size
    """
    global model

    if model is None or not model._is_loaded:
        raise HTTPException(status_code=503, detail="Model not loaded")

    try:
        # Convert uploaded files to list of PIL Images
        images = []
        for file in files:
            contents = await file.read()
            image = Image.open(io.BytesIO(contents)).convert("RGB")
            images.append(image)

        # Batch predict
        import time
        start = time.perf_counter()
        results = model.predict_batch(images, batch_size=batch_size, verbose=False)
        total_time = (time.perf_counter() - start) * 1000

        # Format response
        predictions = []
        for res in results:
            predictions.append(PredictionResponse(
                class_id=int(res["predictions"][0][0]),
                confidence=float(res["probabilities"][0][0]),
                inference_time_ms=res.get("inference_time_ms", 0),
            ))

        return BatchPredictionResponse(
            results=predictions,
            total_time_ms=total_time,
            avg_time_ms=total_time / len(predictions),
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
'''

        # Save server code
        server_path = Path("examples/server_univit.py")
        with open(server_path, "w") as f:
            f.write(server_code)

        logger.info(f"✓ FastAPI server generated: {server_path}")

        print(f"\n✓ FastAPI server generated successfully")
        print(f"  Path: {server_path}")
        print(f"\n  To run the server:")
        print(f"    cd examples")
        print(f"    uvicorn server_univit:app --reload --host 0.0.0.0 --port 8000")
        print(f"\n  Endpoints:")
        print(f"    GET  /           - API info")
        print(f"    GET  /health     - Health check")
        print(f"    POST /predict    - Single image prediction")
        print(f"    POST /predict/batch - Batch prediction")

    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()


def example_4_grpc_server_generator():
    """
    Ví dụ 4: Generate gRPC Server

    Mục tiêu: Tạo gRPC server code cho high-performance deployment
    """
    print("\n" + "=" * 60)
    print("EXAMPLE 4: gRPC Server Generator")
    print("=" * 60)

    logger = setup_logger(level="INFO")

    try:
        # Generate gRPC server code
        grpc_code = '''"""
gRPC Server cho UniViT Model Deployment
Generated by UniViT Library

Usage:
    pip install grpcio grpcio-tools
    python -m grpc_tools.protoc -I. --python_out=. --grpc_python_out=. univit.proto
    python grpc_server.py
"""

import numpy as np
from PIL import Image
import grpc
from concurrent import futures

import univit_pb2
import univit_pb2_grpc


class UniViTServicer(univit_pb2_grpc.UniViTServicer):
    """gRPC Servicer for UniViT"""

    def __init__(self, model_name: str = "faster_vit_0_224"):
        from univit import FasterViTAdapter
        self.model = FasterViTAdapter(model_name)
        self.model.load()
        print(f"UniViT model loaded: {model_name}")

    def Predict(self, request, context):
        """Handle single image prediction"""
        # Convert bytes to PIL Image
        image = Image.frombytes(
            mode="RGB",
            size=(request.width, request.height),
            data=request.image_data,
        )

        # Predict
        result = self.model.predict(image, imgsz=request.imgsz, verbose=False)

        return univit_pb2.PredictResponse(
            class_id=int(result["predictions"][0][0]),
            confidence=float(result["probabilities"][0][0]),
            inference_time_ms=result["inference_time_ms"],
        )

    def PredictBatch(self, request, context):
        """Handle batch prediction"""
        from time import perf_counter

        images = []
        for img_data in request.images:
            image = Image.frombytes(
                mode="RGB",
                size=(img_data.width, img_data.height),
                data=img_data.data,
            )
            images.append(image)

        start = perf_counter()
        results = self.model.predict_batch(images, batch_size=request.batch_size, verbose=False)
        total_time = (perf_counter() - start) * 1000

        predictions = [
            univit_pb2.Prediction(
                class_id=int(r["predictions"][0][0]),
                confidence=float(r["probabilities"][0][0]),
            )
            for r in results
        ]

        return univit_pb2.BatchPredictResponse(
            predictions=predictions,
            total_time_ms=total_time,
        )

    def HealthCheck(self, request, context):
        """Health check"""
        return univit_pb2.HealthResponse(
            status="healthy",
            model_loaded=self.model._is_loaded,
        )


def serve(port: str = "50051", model_name: str = "faster_vit_0_224"):
    """Start gRPC server"""
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=4))
    univit_pb2_grpc.add_UniViTServicer_to_server(
        UniViTServicer(model_name), server
    )
    server.add_insecure_port(f"[::]:{port}")
    server.start()
    print(f"gRPC server started on port {port}")
    server.wait_for_termination()


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", default="50051", help="Port to listen on")
    parser.add_argument("--model", default="faster_vit_0_224", help="Model name")
    args = parser.parse_args()

    serve(args.port, args.model)
'''

        # Generate proto file
        proto_code = '''syntax = "proto3";

package univit;

service UniViT {
    rpc Predict(PredictRequest) returns (PredictResponse);
    rpc PredictBatch(BatchPredictRequest) returns (BatchPredictResponse);
    rpc HealthCheck(HealthRequest) returns (HealthResponse);
}

message ImageData {
    int32 width = 1;
    int32 height = 2;
    bytes data = 3;
}

message PredictRequest {
    ImageData image = 1;
    int32 imgsz = 2;
}

message PredictResponse {
    int32 class_id = 1;
    float confidence = 2;
    float inference_time_ms = 3;
}

message BatchPredictRequest {
    repeated ImageData images = 1;
    int32 batch_size = 2;
    int32 imgsz = 3;
}

message BatchPredictResponse {
    repeated Prediction predictions = 1;
    float total_time_ms = 2;
}

message Prediction {
    int32 class_id = 1;
    float confidence = 2;
}

message HealthRequest {}

message HealthResponse {
    string status = 1;
    bool model_loaded = 2;
}
'''

        # Save files
        proto_path = Path("examples/univit.proto")
        server_path = Path("examples/grpc_server.py")

        with open(proto_path, "w") as f:
            f.write(proto_code)

        with open(server_path, "w") as f:
            f.write(grpc_code)

        logger.info(f"✓ gRPC files generated: {proto_path}, {server_path}")

        print(f"\n✓ gRPC server generated successfully")
        print(f"  Proto: {proto_path}")
        print(f"  Server: {server_path}")
        print(f"\n  To use:")
        print(f"    1. Generate Python code from proto:")
        print(f"       python -m grpc_tools.protoc -I. --python_out=. --grpc_python_out=. univit.proto")
        print(f"    2. Run server: python grpc_server.py")
        print(f"    3. Connect client to port 50051")

    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()


def example_5_triton_server_generator():
    """
    Ví dụ 5: Generate Triton Config

    Mục tiêu: Tạo config cho NVIDIA Triton Inference Server
    """
    print("\n" + "=" * 60)
    print("EXAMPLE 5: Triton Server Config Generator")
    print("=" * 60)

    logger = setup_logger(level="INFO")

    try:
        # Generate Triton config
        triton_code = '''"""
Triton Config Generator cho UniViT

Generated by UniViT Library

Usage:
    1. Export model to ONNX/TensorRT
    2. Generate this config
    3. Deploy to Triton server
"""

import os
from pathlib import Path


def generate_config(model_name: str, version: str = "1", format: str = "onnx"):
    """Generate Triton config for UniViT model"""

    config = f'''name: {model_name}
platform: {format.upper()}_runtime
max_batch_size: 32
input [
  {{
    name: "input"
    data_type: TYPE_FP32
    dims: [3, 224, 224]
  }}
]
output [
  {{
    name: "output"
    data_type: TYPE_FP32
    dims: [1000]
  }}
]
dynamic_batching {{
  preferred_batch_sizes: [8, 16, 32]
  max_queue_delay_microseconds: 100
}}
instance_group [
  {{
    count: 1
    kind: KIND_GPU
  }},
  {{
    count: 1
    kind: KIND_CPU
  }}
]
'''

    return config


def create_model_repository(base_path: str = "triton_models"):
    """Create full Triton model repository"""

    base = Path(base_path)
    base.mkdir(exist_ok=True)

    models = [
        ("fastervit_fp32", "onnx"),
        ("fastervit_fp16", "onnx"),
        ("fastervit_int8", "tensorrt"),
    ]

    for model_name, format in models:
        model_dir = base / model_name / "1"
        model_dir.mkdir(parents=True, exist_ok=True)

        # Save config
        config = generate_config(model_name, format=format)
        (model_dir.parent / "config.pbtxt").write_text(config)

        print(f"Created: {model_dir.parent / 'config.pbtxt'}")


if __name__ == "__main__":
    create_model_repository()
    print("Triton model repository created!")
'''

        # Save Triton config generator
        triton_path = Path("examples/triton_config.py")
        with open(triton_path, "w") as f:
            f.write(triton_code)

        logger.info(f"✓ Triton config generator: {triton_path}")

        print(f"\n✓ Triton config generator created")
        print(f"  Path: {triton_path}")
        print(f"\n  Usage:")
        print(f"    1. Export model to ONNX/TensorRT")
        print(f"    2. Run: python examples/triton_config.py")
        print(f"    3. Deploy triton_models/ to Triton server")

    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()


def cleanup():
    """Cleanup function"""
    cleanup_memory()


def run_all_examples():
    """Chạy tất cả các examples"""
    print("\n" + "=" * 60)
    print("🦄 UniViT Library - Advanced Examples")
    print("=" * 60)

    examples = [
        ("Video Stream", example_1_video_stream_simulation),
        ("Distributed", example_2_distributed_inference),
        ("FastAPI Server", example_3_api_server_generator),
        ("gRPC Server", example_4_grpc_server_generator),
        ("Triton Config", example_5_triton_server_generator),
    ]

    for name, func in examples:
        try:
            func()
        except Exception as e:
            print(f"❌ {name} failed: {e}")

    print("\n" + "=" * 60)
    print("🎉 All Advanced Examples Completed!")
    print("=" * 60)


if __name__ == "__main__":
    run_all_examples()
