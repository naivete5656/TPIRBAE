
method=scratch
backbone=resnet50
for exp_i in {0..10}
do
    CUDA_VISIBLE_DEVICES=2 taskset -c 12-16 python main.py --config_name config/her2st/${method}-${backbone}-tuning --exp_id $exp_i
done
python ./eval/evaluation.py --config_name config/her2st/${method}-${backbone}-tuning  

######################################################################################################################################################

method=clip
backbone=resnet50
for exp_i in {0..10}
do
    CUDA_VISIBLE_DEVICES=1 taskset -c 8-12 python main.py --config_name config/her2st/${method}-${backbone} --exp_id ${exp_i}
    CUDA_VISIBLE_DEVICES=1 taskset -c 8-12 python feature_extraction/fe_main_clip.py --run_name ${method}-${backbone} --trainer TraingCLIPModel --epoch 4 --wo_fold --exp_id $exp_i
    CUDA_VISIBLE_DEVICES=1 taskset -c 8-12 python main.py --config_name config/her2st/${method}-${backbone}-tuning --exp_id $exp_i
done
# python ./eval/evaluation.py --config_name config/her2st/${method}-${backbone}-tuning  


method=bleep
backbone=resnet50
for exp_i in {0..10}
do
    CUDA_VISIBLE_DEVICES=2 taskset -c 12-16 python main.py --config_name config/her2st/${method}-${backbone} --exp_id ${exp_i}
    CUDA_VISIBLE_DEVICES=2 taskset -c 12-16 python feature_extraction/fe_main_clip.py --run_name ${method}-${backbone} --trainer TraingCLIPModel --epoch 4 --wo_fold --exp_id $exp_i
    CUDA_VISIBLE_DEVICES=2 taskset -c 12-16 python main.py --config_name config/her2st/${method}-${backbone}-tuning --exp_id $exp_i
done
python ./eval/evaluation.py --config_name config/her2st/${method}-${backbone}-tuning  

#####################

method=scviclip
backbone=resnet50
for exp_i in {0..10}
do
    # CUDA_VISIBLE_DEVICES=1 taskset -c 8-11 python main.py --config_name config/her2st/${method}-${backbone}  --exp_id $exp_i
    CUDA_VISIBLE_DEVICES=1 taskset -c 8-11 python feature_extraction/fe_main_clip.py --run_name ${method}-${backbone} --trainer TraingCLIPModel --epoch 4 --wo_fold  --exp_id $exp_i
    CUDA_VISIBLE_DEVICES=1 taskset -c 8-11 python main.py --config_name config/her2st/${method}-${backbone}-tuning  --exp_id $exp_i
done
python ./eval/evaluation.py --config_name config/her2st/${method}-${backbone}-tuning  

method=scvi
backbone=resnet50
for exp_i in {0..10}
# for exp_i in {0..5}
# for exp_i in {6..10}
do
    # CUDA_VISIBLE_DEVICES=1 taskset -c 8-11 python main.py --config_name config/her2st/${method}-${backbone}  --exp_id $exp_i
    CUDA_VISIBLE_DEVICES=1 taskset -c 8-11 python feature_extraction/fe_main_clip.py --run_name ${method}-${backbone} --trainer TraingTransCLIPModel --epoch 4 --wo_fold  --exp_id $exp_i
    CUDA_VISIBLE_DEVICES=1 taskset -c 8-11 python main.py --config_name config/her2st/${method}-${backbone}-tuning  --exp_id $exp_i
done

method=scanvi
backbone=resnet50
for exp_i in {0..10}
do
    CUDA_VISIBLE_DEVICES=0 taskset -c 4-7 python main.py --config_name config/her2st/${method}-${backbone}  --exp_id $exp_i
    CUDA_VISIBLE_DEVICES=0 taskset -c 4-7 python feature_extraction/fe_main_clip.py --run_name ${method}-${backbone} --trainer TraingTransCLIPModel --epoch 4 --wo_fold --exp_id $exp_i
    CUDA_VISIBLE_DEVICES=0 taskset -c 4-7 python main.py --config_name config/her2st/${method}-${backbone}-tuning  --exp_id $exp_i 
done

method=scanvi
backbone=resnet50
for exp_i in {0..10}
do
    CUDA_VISIBLE_DEVICES=1 taskset -c 8-11 python main.py --config_name config/her2st/${method}-${backbone} --loss_type clip --exp_id $exp_i
    CUDA_VISIBLE_DEVICES=1 taskset -c 8-11 python feature_extraction/fe_main_clip.py --run_name ${method}-${backbone} --trainer TraingTransCLIPModel --epoch 4 --wo_fold --option clip --exp_id $exp_i
    CUDA_VISIBLE_DEVICES=1 taskset -c 8-11 python main.py --config_name config/her2st/${method}-${backbone}-tuning  --exp_id $exp_i --loss_type clip --exp_id $exp_i
done

method=scanvi
backbone=resnet50
for exp_i in {0..10}
# for exp_i in {6..10}
do
    CUDA_VISIBLE_DEVICES=2 taskset -c 0-4 python main.py --config_name config/her2st/${method}-${backbone} --loss_type anvi  --exp_id $exp_i
    CUDA_VISIBLE_DEVICES=2 taskset -c 0-4 python feature_extraction/fe_main_clip.py --run_name ${method}-${backbone} --trainer TraingTransCLIPModel --epoch 4 --exp_id $exp_i --wo_fold --option anvi
    CUDA_VISIBLE_DEVICES=2 taskset -c 0-4 python main.py --config_name config/her2st/${method}-${backbone}-tuning  --exp_id $exp_i --loss_type anvi 
done

method=scanvi
backbone=resnet50
for exp_i in {0..10}
# for exp_i in {6..10}
do
    CUDA_VISIBLE_DEVICES=2 taskset -c 0-4 python main.py --config_name config/her2st/${method}-${backbone} --loss_type anvi_stop --exp_id $exp_i
    CUDA_VISIBLE_DEVICES=2 taskset -c 0-4 python feature_extraction/fe_main_clip.py --run_name ${method}-${backbone} --trainer TraingTransCLIPModel --epoch 4 --wo_fold --option anvi_stop --exp_id $exp_i
    CUDA_VISIBLE_DEVICES=2 taskset -c 0-4 python main.py --config_name config/her2st/${method}-${backbone}-tuning  --exp_id $exp_i --loss_type anvi_stop
done

method=scanvi
backbone=resnet50
for exp_i in {0..10}
# for exp_i in {6..10}
do
    CUDA_VISIBLE_DEVICES=1 taskset -c 8-11 python main.py --config_name config/her2st/${method}-${backbone} --loss_type multi_task_sig  --exp_id $exp_i
    CUDA_VISIBLE_DEVICES=1 taskset -c 8-11 python feature_extraction/fe_main_clip.py --run_name ${method}-${backbone} --trainer TraingTransCLIPModel --epoch 4 --exp_id $exp_i --wo_fold --option multi_task_sig
    CUDA_VISIBLE_DEVICES=1 taskset -c 8-11 python main.py --config_name config/her2st/${method}-${backbone}-tuning  --exp_id $exp_i --loss_type multi_task_sig 
done