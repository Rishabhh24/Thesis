import argparse
from pathlib import Path

import torch
from ultralytics import YOLO



DEFAULT_MODEL   = "yolo11m.pt"
DEFAULT_EPOCHS  = 100
DEFAULT_BATCH   = 16
DEFAULT_IMGSZ   = 640
DATA_YAML       = "./data/dataset.yaml"
PROJECT_DIR     = "./runs/train"
RUN_NAME        = "construction_base"


def get_device():
    if torch.cuda.is_available():
        device = 0
        print(f"  Using GPU: {torch.cuda.get_device_name(0)} "
              f"({torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB VRAM)")
    else:
        device = "cpu"
        print("⚠️  No GPU detected — training on CPU (will be very slow).")
    return device


def train(model_name: str, epochs: int, batch: int, imgsz: int):
    print("=" * 60)
    print("  Construction Safety AI — Base Training")
    print("=" * 60)
    print(f"\n  Model   : {model_name}")
    print(f"  Epochs  : {epochs}")
    print(f"  Batch   : {batch}")
    print(f"  Image   : {imgsz}px")
    print(f"  Data    : {DATA_YAML}")
    print()

    device = get_device()

  
    model = YOLO(model_name)


    results = model.train(
        data=DATA_YAML,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=device,

     #learning rate
        lr0=0.01,               
        lrf=0.01,               
        momentum=0.937,
        weight_decay=0.0005,
        warmup_epochs=3,        
        cos_lr=True,            

       
        augment=True,
        mosaic=1.0,             
        mixup=0.1,              
        copy_paste=0.1,         
        degrees=15.0,           
        translate=0.1,
        scale=0.5,              
        shear=2.0,
        perspective=0.0001,     
        flipud=0.1,             
        fliplr=0.5,            
        hsv_h=0.015,           
        hsv_s=0.7,              
        hsv_v=0.4,              
        close_mosaic=10,        

        
        patience=50,            
        save=True,
        save_period=10,         
        val=True,
        plots=True,            

  
        project=PROJECT_DIR,
        name=RUN_NAME,
        exist_ok=False,

    
        optimizer="AdamW",      
        workers=4,
        cache=False,            
        verbose=True,
    )

  
    best_weights = Path(PROJECT_DIR) / RUN_NAME / "weights" / "best.pt"
    print("\n" + "=" * 60)
    print("✅ Training complete!")
    print(f"   Best weights: {best_weights}")
    print(f"   Results dir : {Path(PROJECT_DIR) / RUN_NAME}")
    print()
    print("   Metrics from best epoch:")
    print(f"   mAP@50     : {results.results_dict.get('metrics/mAP50(B)', 'N/A'):.4f}")
    print(f"   mAP@50-95  : {results.results_dict.get('metrics/mAP50-95(B)', 'N/A'):.4f}")
    print(f"   Precision  : {results.results_dict.get('metrics/precision(B)', 'N/A'):.4f}")
    print(f"   Recall     : {results.results_dict.get('metrics/recall(B)', 'N/A'):.4f}")
    print()
    print("   Next step: python scripts/03_evaluate.py")
    print("=" * 60)

    return results, str(best_weights)



if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train YOLOv11 for construction site safety")
    parser.add_argument("--model",  type=str, default=DEFAULT_MODEL,  help="YOLO model size")
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS, help="Number of epochs")
    parser.add_argument("--batch",  type=int, default=DEFAULT_BATCH,  help="Batch size")
    parser.add_argument("--imgsz",  type=int, default=DEFAULT_IMGSZ,  help="Image size")
    args = parser.parse_args()

    train(args.model, args.epochs, args.batch, args.imgsz)
