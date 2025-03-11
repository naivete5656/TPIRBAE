import argparse

def get_parse():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config_name",
        type=str,
        default="config/finetuning",
        help="logger path.",
    )
    parser.add_argument("--gpu", type=int, default=[0], help="gpu id")
    parser.add_argument("--fold", type=int, default=0, help="")
    parser.add_argument("--model_path",type=str,default="ckpt",help="")
    args = parser.parse_args()

    return args