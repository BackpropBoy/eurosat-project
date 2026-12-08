import random
import torch
from torchvision import transforms

p2_list = [997.0, 716.0, 474.0, 254.0, 217.0, 198.0, 183.0, 149.0, 60.0, 6.0, 26.0, 15.0, 137.0]
p98_list = [1967.0, 1961.0, 2068.0, 2518.0, 2576.0, 3676.0, 4577.0, 4529.0, 1703.0, 23.0, 3938.0, 2883.0, 4999.0]
mean_list = [1351.5037, 1109.7432, 1034.5206, 938.15985, 1191.4114, 1994.3246, 2361.732, 2289.4978, 728.17456, 11.957504, 1811.8907, 1111.6, 2586.4]
std_list = [229.98463, 289.10812, 354.12387, 554.763, 536.7909, 845.4828, 1065.2993, 1097.7782, 392.9, 3.7733395, 983.0514, 737.5, 1211.0]

p2 = torch.tensor(p2_list, dtype=torch.float32).reshape(13, 1, 1)
p98 = torch.tensor(p98_list, dtype=torch.float32).reshape(13, 1, 1)
mean = torch.tensor(mean_list, dtype=torch.float32).reshape(13, 1, 1)
std = torch.tensor(std_list, dtype=torch.float32).reshape(13, 1, 1)
resize = transforms.Resize((224, 224), antialias=True)


rgb_bands = [3, 2, 1]
nir_bands = [3, 2, 1, 7]
all_bands = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]

flip_h = transforms.RandomHorizontalFlip(p=0.5)
flip_v = transforms.RandomVerticalFlip(p=0.5)
trivial = transforms.TrivialAugmentWide()
crop_tiny = transforms.RandomResizedCrop(64, scale=(0.5, 1.0))
crop_resnet = transforms.RandomResizedCrop(224, scale=(0.5, 1.0))


def prep_rgb(sample):
  image = sample["image"][rgb_bands].float()
  image = torch.clamp(image, min=p2[rgb_bands], max=p98[rgb_bands])
  image = (image - mean[rgb_bands]) / std[rgb_bands]
  sample["image"] = image
  return sample


def prep_rgb_flip(sample):
  image = sample["image"][rgb_bands].float()
  image = torch.clamp(image, min=p2[rgb_bands], max=p98[rgb_bands])
  image = (image - mean[rgb_bands]) / std[rgb_bands]
  image = flip_h(image)
  image = flip_v(image)
  n = random.randint(0, 3)
  image = torch.rot90(image, n, dims=[1, 2])
  image = crop_tiny(image)
  sample["image"] = image
  return sample


def prep_rgb_trivial(sample):
  image = sample["image"][rgb_bands].float()
  image = torch.clamp(image, min=p2[rgb_bands], max=p98[rgb_bands])
  image = (image - p2[rgb_bands]) / (p98[rgb_bands] - p2[rgb_bands]) * 255
  image = image.to(torch.uint8)
  image = trivial(image)
  image = image.float() / 255 * (p98[rgb_bands] - p2[rgb_bands]) + p2[rgb_bands]
  image = (image - mean[rgb_bands]) / std[rgb_bands]
  sample["image"] = image
  return sample

def prep_nir(sample):
  image = sample["image"][nir_bands].float()
  image = torch.clamp(image, min=p2[nir_bands], max=p98[nir_bands])
  image = (image - mean[nir_bands]) / std[nir_bands]
  sample["image"] = image
  return sample


def prep_nir_flip(sample):
  image = sample["image"][nir_bands].float()
  image = torch.clamp(image, min=p2[nir_bands], max=p98[nir_bands])
  image = (image - mean[nir_bands]) / std[nir_bands]
  image = flip_h(image)
  image = flip_v(image)
  n = random.randint(0, 3)
  image = torch.rot90(image, n, dims=[1, 2])
  image = crop_tiny(image)
  sample["image"] = image
  return sample

def prep_all(sample):
  image = sample["image"][all_bands].float()
  image = torch.clamp(image, min=p2[all_bands], max=p98[all_bands])
  image = (image - mean[all_bands]) / std[all_bands]
  sample["image"] = image
  return sample

def prep_all_flip(sample):
  image = sample["image"][all_bands].float()
  image = torch.clamp(image, min=p2[all_bands], max=p98[all_bands])
  image = (image - mean[all_bands]) / std[all_bands]
  image = flip_h(image)
  image = flip_v(image)
  n = random.randint(0, 3)
  image = torch.rot90(image, n, dims=[1, 2])
  image = crop_tiny(image)
  sample["image"] = image
  return sample

def prep_resnet(sample):
  image = sample["image"][rgb_bands].float()
  image = torch.clamp(image, min=p2[rgb_bands], max=p98[rgb_bands])
  image = (image - mean[rgb_bands]) / std[rgb_bands]
  image = resize(image)
  sample["image"] = image
  return sample

def prep_resnet_flip(sample):
  image = sample["image"][rgb_bands].float()
  image = torch.clamp(image, min=p2[rgb_bands], max=p98[rgb_bands])
  image = (image - mean[rgb_bands]) / std[rgb_bands]
  image = flip_h(image)
  image = flip_v(image)
  n = random.randint(0, 3)
  image = torch.rot90(image, n, dims=[1, 2])
  image = crop_resnet(image)
  sample["image"] = image
  return sample

def prep_resnet_trivial(sample):
  image = sample["image"][rgb_bands].float()
  image = torch.clamp(image, min=p2[rgb_bands], max=p98[rgb_bands])
  image = (image - p2[rgb_bands]) / (p98[rgb_bands] - p2[rgb_bands]) * 255
  image = image.to(torch.uint8)
  image = trivial(image)
  image = image.float() / 255 * (p98[rgb_bands] - p2[rgb_bands]) + p2[rgb_bands]
  image = (image - mean[rgb_bands]) / std[rgb_bands]
  image = resize(image)
  sample["image"] = image
  return sample
