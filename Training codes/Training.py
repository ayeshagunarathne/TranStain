import torch
import sys
import os
from utils import save_checkpoint, load_checkpoint, seed_everything,lr_lambda,save_image_patches_training,save_image_patches_validation
#import utils
from torch.utils.data import DataLoader
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
import matplotlib.pyplot as plt
import config
from dataset import Histopathological_Image_Patch_Dataset
from Discriminator import Discriminator
from Generator import Generator



def train_fn(
        discriminator_Source, discriminator_Target, generator_Target, generator_Source, loader, opt_disc, opt_gen, l1,
        mse, d_scaler, g_scaler, epoch, scheduler_disc, scheduler_gen
):
    source_reals = 0
    source_fakes = 0
    total_discriminator_loss = 0
    total_generator_loss = 0
  
    
    image_save_counter = 0  # Counter for saved images
    max_images_to_save = 5  # Maximum images to save - during training
    loop = tqdm(loader, leave=True, desc=f"Training Epoch {epoch + 1}")

    for idx, (target, source) in enumerate(loop):
        target = target.to(config.DEVICE)
        source = source.to(config.DEVICE)

        # Train Discriminators source and target
        with torch.cuda.amp.autocast():
            fake_source = generator_Source(target)  # generate the fake source image
            Discriminator_source_real = discriminator_Source(source)
            Discriminator_source_fake = discriminator_Source(fake_source.detach())
            source_reals += Discriminator_source_real.mean().item()
            source_fakes += Discriminator_source_fake.mean().item()
            Discriminator_source_real_loss = mse(Discriminator_source_real, torch.ones_like(Discriminator_source_real))
            Discriminator_source_fake_loss = mse(Discriminator_source_fake, torch.zeros_like(Discriminator_source_fake))
            Discriminator_source_loss = Discriminator_source_real_loss + Discriminator_source_fake_loss

            fake_target = generator_Target(source)  # Generate the fake target image
            Discriminator_target_real = discriminator_Target(target)
            Discriminator_target_fake = discriminator_Target(fake_target.detach())
            Discriminator_target_real_loss = mse(Discriminator_target_real, torch.ones_like(Discriminator_target_real))
            Discriminator_target_fake_loss = mse(Discriminator_target_fake, torch.zeros_like(Discriminator_target_fake))
            Discriminator_target_loss = Discriminator_target_real_loss + Discriminator_target_fake_loss

            # putting together
            Discriminator_loss = (Discriminator_source_loss + Discriminator_target_loss) / 2
            total_discriminator_loss += Discriminator_loss.item()

        opt_disc.zero_grad()
        d_scaler.scale(Discriminator_loss).backward()
        d_scaler.step(opt_disc)
        d_scaler.update()

        # Train Generators - source and target
        with torch.cuda.amp.autocast():
            # adversarial loss for both generators
            Discriminator_source_fake = discriminator_Source(fake_source)
            Discriminator_target_fake = discriminator_Target(fake_target)
            loss_Generator_source = mse(Discriminator_source_fake, torch.ones_like(Discriminator_source_fake))
            loss_Generator_target = mse(Discriminator_target_fake, torch.ones_like(Discriminator_target_fake))

            # cycle loss
            cycle_target = generator_Target(fake_source)
            cycle_source = generator_Source(fake_target)
            cycle_target_loss = l1(target, cycle_target)
            cycle_source_loss = l1(source, cycle_source)

            # identity loss
            identity_target = generator_Target(target)
            identity_source = generator_Source(source)
            identity_target_loss = l1(target, identity_target)
            identity_source_loss = l1(source, identity_source)

            # adding all togethor
            Generator_loss = (
                    loss_Generator_target
                    + loss_Generator_source
                    + cycle_target_loss * config.LAMBDA_CYCLE
                    + cycle_source_loss * config.LAMBDA_CYCLE
                    + identity_target_loss * config.LAMBDA_IDENTITY
                    + identity_source_loss * config.LAMBDA_IDENTITY
            )

            total_generator_loss += Generator_loss.item()

        opt_gen.zero_grad()
        g_scaler.scale(Generator_loss).backward()
        g_scaler.step(opt_gen)
        g_scaler.update()

        if image_save_counter < max_images_to_save:
                    try:
                        save_image_patches_training(
                            source = source,
                            target = target,
                            fake_source=fake_source,
                            fake_target=fake_target,
                            cycle_source = cycle_source,
                            cycle_target = cycle_target,
                            idx=idx,
                            epoch=epoch,
                            base_output_dir="saved_images/training_results"
                        )
                        print(f"Images saved successfully for epoch {epoch + 1}, index {idx + 1}")
                        image_save_counter += 1

                    except Exception as e:
                        print(f"Error saving images for epoch {epoch + 1}, index {idx + 1}: {e}")

        

        loop.set_postfix(Source_real=source_reals / (idx + 1), Source_fake=source_fakes / (idx + 1))

    avg_discriminator_loss = total_discriminator_loss / len(loader)
    avg_generator_loss = total_generator_loss / len(loader)
 
    print(
        f"Epoch [{epoch + 1}] - Discriminator Loss: {avg_discriminator_loss:.4f}, Generator Loss: {avg_generator_loss:.4f}")

    scheduler_disc.step()
    LR_Disc = scheduler_disc.get_last_lr()
    print(f'Learning rate of discrminator : {LR_Disc}') 
    scheduler_gen.step()
    LR_Gen = scheduler_gen.get_last_lr()
    print(f'Learning rate of generator : {LR_Gen}') 

    return avg_discriminator_loss, avg_generator_loss


def validate_fn( generator_Target, generator_Source, discriminator_Target, val_loader, l1, mse,
                epoch):
   
    generator_Target.eval()
    generator_Source.eval()
    discriminator_Target.eval()

    loop = tqdm(val_loader, leave=True, desc=f"Validation Epoch {epoch + 1}")
    total_val_loss = 0
    cycle_loss = 0
    identity_loss = 0
    adversarial_loss = 0

    image_save_counter = 0  
    max_images_to_save = 25  # Maximum no of images to save

    with torch.no_grad():

        for idx, (_, source) in enumerate(loop):
            
            source = source.to(config.DEVICE)

            with torch.cuda.amp.autocast():
                # Source -> Target
                fake_target = generator_Target(source)
                cycle_source = generator_Source(fake_target)        
                identity_source = generator_Source(source)
            

                # Cycle-consistency loss                
                cycle_source_loss = l1(source, cycle_source)
                # Identity loss                
                identity_source_loss = l1(source, identity_source)
                # Adversarial loss             
                adv_loss_fake_target = mse(discriminator_Target(fake_target),
                                      torch.ones_like(discriminator_Target(fake_target)))

                total_cycle_loss = cycle_source_loss
                total_identity_loss = identity_source_loss
                total_adversarial_loss = adv_loss_fake_target

                # Total loss
                batch_loss = (
                        total_cycle_loss
                        + total_identity_loss
                        + total_adversarial_loss
                )

                total_val_loss += batch_loss.item()
                cycle_loss += total_cycle_loss.item()
                identity_loss += total_identity_loss.item()
                adversarial_loss += total_adversarial_loss.item()

                if image_save_counter < max_images_to_save:
                    try:
                        save_image_patches_validation(
                            fake_target=fake_target,
                            idx=idx,
                            epoch=epoch,
                            base_output_dir="saved_images/validation_results"
                        )
                        print(f"Images saved successfully for epoch {epoch + 1}, index {idx + 1}")
                        image_save_counter += 1

                    except Exception as e:
                        print(f"Error saving images for epoch {epoch + 1}, index {idx + 1}: {e}")

    # Average losses
    total_val_loss /= len(val_loader)
    cycle_loss /= len(val_loader)
    identity_loss /= len(val_loader)
    adversarial_loss /= len(val_loader)

    print(f"Validation Loss at Epoch {epoch + 1}: {total_val_loss}")
    print(f"Cycle Loss: {cycle_loss}")
    print(f"Identity Loss: {identity_loss}")
    print(f"Adversarial Loss: {adversarial_loss}")

    generator_Source.train()  # Setting generator back to training mode
    generator_Target.train()
    #discriminator_Source.train()
    discriminator_Target.train()

    return total_val_loss


def main():

    #seed_everything()
    discriminator_Source = Discriminator(in_channels=3).to(config.DEVICE)
    discriminator_Target = Discriminator(in_channels=3).to(config.DEVICE)
    generator_Source = Generator(img_size=(256, 256),
                                 window_size=8, depths=[4,4],
                                 embed_dim=48, num_heads=[4,4], mlp_ratio=2).to(config.DEVICE)
    generator_Target = Generator(img_size=(256, 256),
                                 window_size=8, depths=[4,4],
                                 embed_dim=48, num_heads=[4,4], mlp_ratio=2).to(config.DEVICE)

    # defining optimizers for generators and discriminators.
    opt_disc = optim.Adam(
        list(discriminator_Source.parameters()) + list(discriminator_Target.parameters()),
        lr=config.LEARNING_RATE,
        betas=(0.5, 0.999),
    )

    opt_gen = optim.Adam(
        list(generator_Target.parameters()) + list(generator_Source.parameters()),
        lr=config.LEARNING_RATE,
        betas=(0.5, 0.999),
    )

    L1 = nn.L1Loss()
    mse = nn.MSELoss()

    if config.LOAD_MODEL:
        load_checkpoint(
            config.CHECKPOINT_GENERATOR_SOURCE,
            generator_Source,
            opt_gen,
            config.LEARNING_RATE,
        )
        load_checkpoint(
            config.CHECKPOINT_GENERATOR_TARGET,
            generator_Target,
            opt_gen,
            config.LEARNING_RATE,
        )
        load_checkpoint(
            config.CHECKPOINT_DISCRIMINATOR_SOURCE,
            discriminator_Source,
            opt_disc,
            config.LEARNING_RATE,
        )
        load_checkpoint(
            config.CHECKPOINT_DISCRIMINATOR_TARGET,
            discriminator_Target,
            opt_disc,
            config.LEARNING_RATE,
        )

    dataset = Histopathological_Image_Patch_Dataset(
        root_source=config.TRAIN_DIR + "/Oulu_Dataset_original_size_4480_patches",
        root_target=config.TRAIN_DIR + "/Mitos-atypia_hamamastu_cropped_4480_random_picked",
        transform=config.Train_transforms,
    )
    val_dataset = Histopathological_Image_Patch_Dataset(
        root_source=config.VAL_DIR + "/Val_patches_oulu_25_images",
        root_target=config.VAL_DIR + "/Val_patches_hamamastu_25_images",
        transform=config.Val_transforms,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=1,
        shuffle=False,
        pin_memory=True,
    )
    loader = DataLoader(
        dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=True,
        num_workers=config.NUM_WORKERS,
        pin_memory=True,
    )
    g_scaler = torch.cuda.amp.GradScaler()
    d_scaler = torch.cuda.amp.GradScaler()

    scheduler_disc = optim.lr_scheduler.LambdaLR(opt_disc, lr_lambda = lr_lambda)
    scheduler_gen = optim.lr_scheduler.LambdaLR(opt_gen, lr_lambda = lr_lambda)

    discriminator_losses = []
    generator_losses = []
    validation_losses = []
    
    for epoch in range(config.NUM_EPOCHS):
        print(f"Starting epoch {epoch + 1}/{config.NUM_EPOCHS}")

        avg_discriminator_loss,avg_generator_loss = train_fn(
            discriminator_Source,
            discriminator_Target,
            generator_Target,
            generator_Source,
            loader,
            opt_disc,
            opt_gen,
            L1,
            mse,
            d_scaler,
            g_scaler,
            epoch,
            scheduler_disc,
            scheduler_gen
        )

        discriminator_losses.append(avg_discriminator_loss)
        generator_losses.append(avg_generator_loss)
        
        # validation
        val_loss = validate_fn(generator_Target, generator_Source, discriminator_Target, 
                               val_loader, L1, mse, epoch)
        validation_losses.append(val_loss)

        
        if config.SAVE_MODEL and (epoch + 1) in [5,10,15,20,25,30]:
            save_checkpoint(generator_Source, opt_gen, filename=f"{config.CHECKPOINT_GENERATOR_SOURCE}_EPOCH_{epoch + 1}.pth.tar")
            save_checkpoint(generator_Target, opt_gen, filename=f"{config.CHECKPOINT_GENERATOR_TARGET}_EPOCH_{epoch + 1}.pth.tar")
            save_checkpoint(discriminator_Source, opt_disc, filename=f"{config.CHECKPOINT_DISCRIMINATOR_SOURCE}_EPOCH_{epoch + 1}.pth.tar")
            save_checkpoint(discriminator_Target, opt_disc, filename=f"{config.CHECKPOINT_DISCRIMINATOR_TARGET}_EPOCH_{epoch + 1}.pth.tar")     
        

    plt.figure(figsize=(10, 5))
    plt.plot(range(1, config.NUM_EPOCHS + 1), validation_losses, label='Validation Loss', color='blue')
    plt.title('Validation Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    #plt.xticks(range(1, config.NUM_EPOCHS + 5))
    plt.legend()
    plt.show()


    plt.figure(figsize=(10, 5))
    plt.plot(range(1, config.NUM_EPOCHS + 1), discriminator_losses, label='Discriminator Loss', color='red')
    plt.plot(range(1, config.NUM_EPOCHS + 1), generator_losses, label='Generator Loss', color='green')
    plt.title('Training Losses')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.show()


if __name__ == "__main__":
    main()

