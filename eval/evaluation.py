import argparse
from pathlib import Path

import numpy as np
import torch


def get_parse():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config_name",
        type=str,
        default="config/her2st/scanvi-resnet50",
        help="logger path.",
    )
    parser.add_argument("--save_day", action="store_true")
    parser.add_argument("--exp_id", type=int, default=0)
    parser.add_argument("--loss_type", type=str, default=None)
    parser.add_argument("--trainable", type=str, default=None)
    args = parser.parse_args()

    return args


if __name__ == "__main__":
    args = get_parse()
    run_name = Path(args.config_name).stem
    if args.loss_type is not None:
        prj_names = run_name.split("-")
        method = prj_names[0] + "_" + args.loss_type
        run_name = "-".join([method] + prj_names[1:])

    print(run_name)
    model, backbone = run_name.split("-")

    save_path = Path(f"outputs/test_result/{backbone}/{model}")

    accs = []
    bacs = []
    mac_f1s = []
    for exp in range(10):
        result_dirs = sorted(save_path.joinpath(str(exp)).iterdir())

        acc_list, f1_list, mac_f1_list = [], [], []
        for result_dir in result_dirs:
            acc_list.append(torch.load(f"{result_dir}/accs"))
            f1_list.append(torch.load(f"{result_dir}/bac"))
            mac_f1_list.append(torch.load(f"{result_dir}/mac_f1"))

        accs.append(np.stack(acc_list).mean(0))
        bacs.append(np.stack(f1_list).mean(0))
        mac_f1s.append(torch.load(f"{result_dir}/mac_f1"))
    print(f"acc {np.stack(accs).mean(0)}")
    print(f"balanced accuracy {np.stack(bacs).mean(0)}")
    print(f"mac_f1 {np.stack(bacs).mean(0)}")

    with open(f"{save_path}/{model}-{backbone}.txt", "w") as file:
        file.write("accs, balanced accs, mac_f1 \n")
        file.write(
            f"{np.stack(accs).mean(0)}, {np.stack(bacs).mean(0)}, {np.stack(bacs).mean(0)}\n"
        )
