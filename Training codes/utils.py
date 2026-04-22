import random, torch, os, numpy as np
import config
from torchvision.utils import save_image


def save_checkpoint(model, optimizer, filename="my_checkpoint.pth.tar"):
    print("=> Saving checkpoint")
    checkpoint = {
        "state_dict": model.state_dict(),
        "optimizer": optimizer.state_dict(),
    }
    torch.save(checkpoint, filename)


def load_checkpoint(checkpoint_file, model, optimizer, lr):
    print("=> Loading checkpoint")
    checkpoint = torch.load(checkpoint_file, map_location=config.DEVICE)
    model.load_state_dict(checkpoint["state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer"])

    # manually setting the learning rate for the optimizer when loading a model checkpoint, ensuring that the
    # optimizer uses the correct learning rate specified in current setup instead of retaining the learning rate
    # saved in the checkpoint.
    for param_group in optimizer.param_groups:
        param_group["lr"] = lr



def seed_everything(seed=42):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def save_image_patches_training(source,target,fake_source, fake_target,cycle_source,cycle_target, idx, epoch, base_output_dir="saved_images"):
    # Converting images from [-1, 1] to [0, 1] range
    source = source * 0.5 + 0.5
    fake_source = fake_source * 0.5 + 0.5
    target = target * 0.5 + 0.5
    fake_target = fake_target * 0.5 + 0.5
    cycle_source = cycle_source * 0.5 + 0.5
    cycle_target = cycle_target * 0.5 + 0.5
    
    epoch_output_dir = os.path.join(base_output_dir, f"epoch_{epoch + 1}")
    os.makedirs(epoch_output_dir, exist_ok=True)

    # Saving original source image
    source_filename = os.path.join(epoch_output_dir, f"source_epoch_{epoch + 1}_idx_{idx + 1}.tiff")
    save_image(source, source_filename)

    # Saving fake source image
    fake_source_filename = os.path.join(epoch_output_dir, f"fake_source_epoch_{epoch + 1}_idx_{idx + 1}.tiff")
    save_image(fake_source, fake_source_filename)

    # Saving target image
    target_filename = os.path.join(epoch_output_dir, f"target_epoch_{epoch + 1}_idx_{idx + 1}.tiff")
    save_image(target, target_filename)

    # Saving fake target image
    fake_target_filename = os.path.join(epoch_output_dir, f"fake_target_epoch_{epoch + 1}_idx_{idx + 1}.tiff")
    save_image(fake_target, fake_target_filename)

     # Saving cycle source image
    cycle_source_filename = os.path.join(epoch_output_dir, f"cycle_source_epoch_{epoch + 1}_idx_{idx + 1}.tiff")
    save_image(cycle_source, cycle_source_filename)

    # Saving cycle target image
    cycle_target_filename = os.path.join(epoch_output_dir, f"cycle_target_epoch_{epoch + 1}_idx_{idx + 1}.tiff")
    save_image(cycle_target, cycle_target_filename)


def save_image_patches_validation(fake_target, idx, epoch, base_output_dir="saved_images"):
    # Converting images from [-1, 1] to [0, 1] range
    #source = source * 0.5 + 0.5
    #fake_source = fake_source * 0.5 + 0.5
    #target = target * 0.5 + 0.5
    fake_target = fake_target * 0.5 + 0.5

    epoch_output_dir = os.path.join(base_output_dir, f"epoch_{epoch + 1}")
    os.makedirs(epoch_output_dir, exist_ok=True)

    # Saving original source image
    #source_filename = os.path.join(epoch_output_dir, f"source_epoch_{epoch + 1}_idx_{idx + 1}.tiff")
    #save_image(source, source_filename)

    # Saving fake source image
    #fake_source_filename = os.path.join(epoch_output_dir, f"fake_source_epoch_{epoch + 1}_idx_{idx + 1}.tiff")
    #save_image(fake_source, fake_source_filename)

    # Saving target image
    #target_filename = os.path.join(epoch_output_dir, f"target_epoch_{epoch + 1}_idx_{idx + 1}.tiff")
    #save_image(target, target_filename)

    # Saving fake target image
    fake_target_filename = os.path.join(epoch_output_dir, f"fake_target_epoch_{epoch + 1}_idx_{idx + 1}.tiff")
    save_image(fake_target, fake_target_filename)
    


def save_image_patches_Testing(fake_source,fake_target, idx, base_output_dir="saved_images"):
    # Converting images from [-1, 1] to [0, 1] range
    #source = source * 0.5 + 0.5
    fake_source = fake_source * 0.5 + 0.5
    #target = target * 0.5 + 0.5
    fake_target = fake_target * 0.5 + 0.5

    
    # Saving original source image
    #source_filename = os.path.join(base_output_dir, f"source_epoch_idx_{idx + 1}.tiff")
    #save_image(source, source_filename)

    # Saving fake source image
    fake_source_filename = os.path.join(base_output_dir, f"fake_source_idx_{idx + 1}.tiff")
    save_image(fake_source,fake_source_filename)

    # Saving target image
    #target_filename = os.path.join(base_output_dir, f"target_epoch_idx_{idx + 1}.tiff")
    #save_image(target, target_filename)

    # Saving fake target image
    fake_target_filename = os.path.join(base_output_dir, f"fake_target_idx_{idx + 1}.tiff")
    save_image(fake_target,fake_target_filename)
    
    

# Lr selection - when epoch>100 , Lr is set to linearly decay
def lr_lambda(epoch):
        if epoch < 100:
            return 1.0
        else:
            return max(0.0, 1 - (epoch - 100) / (config.NUM_EPOCHS - 100))