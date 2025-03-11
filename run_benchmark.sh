
method=scratch
backbone=resnet50
for exp_i in {0..10}
do
    CUDA_VISIBLE_DEVICES=2 taskset -c 12-16 python main.py --config_name config/her2st/${method}-${backbone}-tuning --exp_id $exp_i
done


######################################################################################################################################################

method=clip
backbone=resnet50
for exp_i in {0..10}
do
    CUDA_VISIBLE_DEVICES=1 taskset -c 8-12 python main.py --config_name config/her2st/${method}-${backbone} --exp_id $exp_i
    # CUDA_VISIBLE_DEVICES=2 taskset -c 12-16 python feature_extraction/fe_main_clip.py --run_name ${method}-${backbone} --trainer TraingCLIPModel --epoch 4 --wo_fold --exp_id $exp_i
    # CUDA_VISIBLE_DEVICES=2 taskset -c 12-16 python main.py --config_name config/her2st/${method}-${backbone}-tuning --exp_id $exp_i
done

method=bleep
backbone=resnet50
for exp_i in {0..10}
do
    CUDA_VISIBLE_DEVICES=2 taskset -c 12-16 python main.py --config_name config/her2st/${method}-${backbone} --exp_id $exp_i
    CUDA_VISIBLE_DEVICES=2 taskset -c 12-16 python feature_extraction/fe_main_clip.py --run_name ${method}-${backbone} --trainer TraingCLIPModel --epoch 4 --wo_fold --exp_id $exp_i
    CUDA_VISIBLE_DEVICES=2 taskset -c 12-16 python main.py --config_name config/her2st/${method}-${backbone}-tuning --exp_id $exp_i
done