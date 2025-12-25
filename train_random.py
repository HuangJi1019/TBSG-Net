# python imports
import argparse
import os
import time
import datetime
from pprint import pprint

import ipdb
# torch imports
import torch
import torch.nn as nn
import torch.utils.data
import yaml
# for visualization
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

# our code
from libs.core import load_config
from libs.datasets import make_dataset, make_data_loader, SUPPORT_DATASET
from libs.modeling import make_meta_arch
from libs.utils import (cotrain_random_one_epoch, ANETdetection,
                        save_checkpoint, make_optimizer, make_scheduler,
                        fix_random_seed, ModelEma)
from libs.utils.train_utils import (valid_one_epoch_charades)

print(torch.cuda.is_available())
print(torch.cuda.device_count())

os.environ['CUDA_LAUNCH_BLOCKING'] = "1" 
def print_highlight(message):
    print("#" * 10, " ", message, " ", "#" * 10)


def save_config(d, path):
    with open(path, "w") as o_f:
        yaml.safe_dump(d, o_f)
    return


################################################################################
def main(args):
    """main function that handles training / inference
    """

    """0. setup parameters / folders"""
    # parse args
    args.start_epoch = 0
    print_highlight(args.config)
    if os.path.isfile(args.config):
        cfg = load_config(args.config)
    else:
        raise ValueError("Config file does not exist.")
    print_highlight("config")

    # prep for output folder (based on time stamp)
    if not os.path.exists(cfg['output_folder']):
        os.mkdir(cfg['output_folder'])
    cfg_filename = os.path.basename(args.config).replace('.yaml', '')
    if len(args.output) == 0:
        ts = datetime.datetime.fromtimestamp(int(time.time()))
        ckpt_folder = os.path.join(
            cfg['output_folder'], cfg_filename + '_' + str(ts))
    else:
        ckpt_folder = os.path.join(
            cfg['output_folder'], cfg_filename + '_' + str(args.output))
    if not os.path.exists(ckpt_folder):
        os.mkdir(ckpt_folder)
    # tensorboard writer
    tb_writer = SummaryWriter(os.path.join(ckpt_folder, 'logs'))

    # fix the random seeds (this will fix everything)
    rng_generator = fix_random_seed(cfg['init_rand_seed'], include_cuda=True)

    # re-scale learning rate / # workers based on number of GPUs
    cfg['opt']["learning_rate"] *= len(cfg['devices'])
    cfg['loader']['num_workers'] *= len(cfg['devices'])
    save_config(cfg, os.path.join(ckpt_folder, "config.yaml"))
    tad_loss_weight = cfg["train_cfg"]["tad_loss_weight"] if "tad_loss_weight" in cfg[
        "train_cfg"] else 1.0  # loss weight
    mr_loss_weight = cfg["train_cfg"]["mr_loss_weight"] if "mr_loss_weight" in cfg["train_cfg"] else 1.0
    print_highlight("tad loss weight, %.2f, mr loss weight, %.2f" % (tad_loss_weight, mr_loss_weight))

    """1. create dataset / dataloader"""
    dataset = cfg_filename.split("_")[0]
    print_highlight(dataset)
    assert dataset in SUPPORT_DATASET, f"{dataset} is not supported currently"
    print_highlight("dataset_name: " + cfg["dataset_name"])
    # specific dataset
    train_dataset = make_dataset(cfg['dataset_name'], True, cfg['train_split'], **cfg[dataset])
    # update cfg based on dataset attributes (fix to epic-kitchens)
    train_db_vars = train_dataset.get_attributes()
    cfg['model']['train_cfg']['head_empty_cls'] = train_db_vars['empty_label_ids']

    # set task
    assert args.data_type in ["all", "tad", "mr"], "data_type %s not support yet!" % (args.data_type)
    print_highlight("data_type " + args.data_type)
    train_dataset.get_type(args.data_type)
    train_loader = make_data_loader(train_dataset, True, rng_generator, **cfg['loader'])

    # validation dataset, default None
    val_dataset = None
    val_loader = None
    if args.val_freq > 0:
        assert len(cfg['val_split']) > 0, "Test set must be specified!"
        val_dataset = make_dataset(cfg['dataset_name'], False, cfg['val_split'], **cfg[dataset])
        val_dataset.get_type(args.data_type)
        # set bs = 1, and disable shuffle
        val_loader = make_data_loader(val_dataset, False, None, 1, cfg['loader']['num_workers'])
        # mkdir for raw val_data
        os.makedirs(os.path.join(ckpt_folder, "submission_data"), exist_ok=True)
        # validation setting
        if cfg["valid_type"] in ["charades"]:
            val_db_vars = val_dataset.get_attributes()
            det_eval = ANETdetection(
                val_dataset.json_file,
                val_dataset.split[0],
                tiou_thresholds=val_db_vars['tiou_thresholds']
            )
        else:
            raise NotImplemented(f"{cfg['valid_type']} not implemented yet.")

    """2. create model, optimizer, and scheduler"""
    # model
    model = make_meta_arch(cfg['model_name'], **cfg['model'])

    has_params = False
    print(f"Using device: {cfg['devices']}")
    model = model.to(cfg['devices'][0])

    
    model = nn.DataParallel(model, device_ids=cfg['devices'])
    # optimizer
    optimizer = make_optimizer(model, cfg['opt'])
    # schedul
    num_iters_per_epoch = len(train_loader)
    scheduler = make_scheduler(optimizer, cfg['opt'], num_iters_per_epoch)

    # enable model EMA
    print_highlight("Using model EMA ...")
    # print("Using model EMA ...")
    model_ema = ModelEma(model)

    """3. Resume from model / Misc"""
    best_map = 0
    # assert not (bool(args.resume) and bool(args.checkpoint))
    if args.checkpoint:
        print_highlight("loading checkpoint, %s " % args.checkpoint)
        if os.path.isfile(args.checkpoint):
            # load ckpt
            checkpoint = torch.load(
                args.checkpoint,
                map_location=lambda storage, loc: storage.cuda(cfg['devices'][1]) #cuda
            )
            model.load_state_dict(checkpoint['state_dict'])
            model_ema.module.load_state_dict(checkpoint['state_dict_ema'])
            print("=> loaded checkpoint '{:s}' (epoch {:d}".format(
                args.checkpoint, checkpoint['epoch']
            ))
            del checkpoint
        else:
            print("=> no checkpoint found at '{}'".format(args.resume))
            return
    if args.resume:
        if os.path.isfile(args.resume):
            # load ckpt, reset epoch / best resume
            checkpoint = torch.load(args.resume,
                                    map_location=lambda storage, loc: storage.cuda(
                                        cfg['devices'][1]))
            args.start_epoch = checkpoint['epoch']
            model.load_state_dict(checkpoint['state_dict'])
            model_ema.module.load_state_dict(checkpoint['state_dict_ema'])
            # also load the optimizer / scheduler if necessary
            optimizer.load_state_dict(checkpoint['optimizer'])
            scheduler.load_state_dict(checkpoint['scheduler'])
            best_map = checkpoint["best_map"] if "best_map" in checkpoint else 0
            print("=> loaded checkpoint '{:s}' (epoch {:d}".format(
                args.resume, checkpoint['epoch']
            ))
            model.module.set_iter_count(args.start_epoch * num_iters_per_epoch)
            del checkpoint
        else:
            print("=> no checkpoint found at '{}'".format(args.resume))
            return

    # save the current config
    with open(os.path.join(ckpt_folder, 'config.txt'), 'w') as fid:
        pprint(cfg, stream=fid)
        fid.flush()

    """4. training / validation loop"""
    print_highlight("\nStart training model {:s} ...".format(cfg['model_name']))

    # start training
    # max_epochs = cfg['opt'].get(
    #     'early_stop_epochs',
    #     cfg['opt']['epochs'] + cfg['opt']['warmup_epochs']
    # )
    max_epochs = cfg['opt']['epochs']
    model.module.set_tensorboard(tb_writer)
    epoch_times = []
    for epoch in range(args.start_epoch, max_epochs):
        # train individually or cotrain w. random sampling
        start = time.time()
        cotrain_random_one_epoch(
            train_loader,
            model,
            optimizer,
            scheduler,
            epoch,
            max_epochs,
            model_ema=model_ema,
            clip_grad_l2norm=cfg['train_cfg']['clip_grad_l2norm'],
            tb_writer=tb_writer,
            print_freq=args.print_freq,
            tad_loss_weight=tad_loss_weight,
            mr_loss_weight=mr_loss_weight,
        )
        end = time.time()
        epoch_time = end - start
        epoch_times.append(epoch_time)
        
            
        best_model = False

        # validation skip some epoch
        if epoch < args.skip_val_epoch:
            continue

        # validation
        if args.val_freq > 0 and (epoch + 1) % args.val_freq == 0:
            use_cuda = torch.cuda.is_available()
            if use_cuda:
                torch.cuda.synchronize()
            t0 = time.time()
            if cfg["valid_type"] == "charades":
                tad_map, charades_perform, mr_performan = valid_one_epoch_charades(
                    val_loader,
                    model=model_ema.module,
                    curr_epoch=epoch,
                    evaluator=det_eval,  # det_eval
                    output_file=os.path.join(ckpt_folder, "eval_results.pkl"),
                    ext_score_file=cfg['test_cfg']['ext_score_file'],
                    tb_writer=tb_writer,
                    print_freq=100,
                )
                # mAP = charades_perform
                mAP = tad_map
            if use_cuda:
                torch.cuda.synchronize()
            t1 = time.time()
            inference_total = t1 - t0
            try:
                num_videos = len(val_loader.dataset)
            except Exception:
                # 回退到批次数 * batch_size（最后一个 batch 可能不同）
                num_videos = sum([b[0].size(0) if isinstance(b[0], torch.Tensor) else 1 for b in val_loader])
            try:
                num_batches = len(val_loader)
            except Exception:
                num_batches = 0
                
            # if use_cuda:
            #     peak_alloc_mb = torch.cuda.max_memory_allocated(device) / 1024**2
            #     peak_reserved_mb = torch.cuda.max_memory_reserved(device) / 1024**2
            #     print(f"Val inference: total {inference_total:.3f}s | peak_alloc {peak_alloc_mb:.1f} MB | peak_reserved {peak_reserved_mb:.1f} MB")
            #     try:
            #         tb_writer.add_scalar('val/inference_total_s', inference_total, epoch)
            #         tb_writer.add_scalar('val/peak_alloc_mb', peak_alloc_mb, epoch)
            #         tb_writer.add_scalar('val/peak_reserved_mb', peak_reserved_mb, epoch)
            #     except Exception:
            #         pass
                
            avg_per_video = inference_total / max(1, num_videos)
            avg_per_batch = inference_total / max(1, num_batches)
            print(f"Validation inference time: total {inference_total:.3f}s | per-video {avg_per_video:.4f}s | per-batch {avg_per_batch:.4f}s")
            # 可写入 tensorboard
            try:
                tb_writer.add_scalar('val/inference_total_s', inference_total, epoch)
                tb_writer.add_scalar('val/inference_per_video_s', avg_per_video, epoch)
                tb_writer.add_scalar('val/inference_per_batch_s', avg_per_batch, epoch)
            except Exception:
                pass

            best_map = max(mAP, best_map)
            # save best model
            if best_map == mAP:  best_model = True

        # save ckpt once in a while
        if (((epoch + 1) == max_epochs) or (
                (args.ckpt_freq > 0) and ((epoch + 1) % args.ckpt_freq == 0)) or best_model):
            save_states = {
                'epoch': epoch + 1,
                'state_dict': model.state_dict(),
                'scheduler': scheduler.state_dict(),
                'optimizer': optimizer.state_dict(),
                'best_map': best_map,
            }
            save_states['state_dict_ema'] = model_ema.module.state_dict()
            save_checkpoint(
                save_states,
                best_model,
                file_folder=ckpt_folder,
                file_name='epoch_{:03d}.pth.tar'.format(epoch + 1)
            )
            
    if len(epoch_times)>0:
        total_time = sum(epoch_times)
        avg_epoch_time = total_time / len(epoch_times)
        print(f"Finished {len(epoch_times)} epochs. avg epoch time: {avg_epoch_time:.2f}s, total training time: {total_time:.2f}s")
    # wrap up
    tb_writer.close()
    print("All done!")
    return


################################################################################
if __name__ == '__main__':
    """Entry Point"""
    # the arg parser
    parser = argparse.ArgumentParser(
        description='Train a point-based transformer for action localization')
    parser.add_argument('--config', default="configs/charades/charades_i3dsgClip_bs4_40e_stop35e_warm15_test_sgweight_gnnts_weight_0110.yaml", type=str,
                        help='path to a config file')
    parser.add_argument('-p', '--print-freq', default=50, type=int,
                        help='print frequency (default: 10 iterations)')
    parser.add_argument('-c', '--ckpt-freq', default=5, type=int,
                        help='checkpoint frequency (default: every 5 epochs)')
    parser.add_argument('--val-freq', default=1, type=int,
                        help='validation frequency (default: every 1 epochs), <0 means no val')
    parser.add_argument('--output', default='mr', type=str,
                        help='name of exp folder (default: none)')
    parser.add_argument('--resume', default='', type=str, metavar='PATH',
                        help='path to a checkpoint (default: none), load ckpt and schedule')
    parser.add_argument('--checkpoint', default='', type=str, metavar='PATH',
                        help='path to a checkpoint (default: none), only load ckpt')
    parser.add_argument('--skip-val-epoch', default=-1, type=int,
                        help='first epoch not to save checkpoint and validation')
    parser.add_argument("--data_type", type=str, default="mr")
    args = parser.parse_args()

    main(args)