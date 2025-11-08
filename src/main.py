# src/main.py
import argparse

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=['train','inference'], required=True)
    parser.add_argument('--image', type=str, help='image path for inference')
    parser.add_argument('--model', type=str, help='model path for inference')
    args = parser.parse_args()

    if args.mode == 'train':
        # import here so modules don't run at import time in spawned processes
        from train import train
        train()
    elif args.mode == 'inference':
        if not args.image or not args.model:
            raise ValueError('Provide --image and --model for inference')
        from inference import predict_image
        predict_image(args.image, args.model)

if __name__ == '__main__':
    main()
