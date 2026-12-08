import torch
from torch import nn
from torchvision.models import resnet18, ResNet18_Weights
from src.models import ResNet18, TinyVgg, TinyVgg2

learned_model = resnet18(weights=ResNet18_Weights.DEFAULT)

if torch.cuda.is_available():
  device = "cuda"
elif torch.backends.mps.is_available():
  device = "mps"
else:
  device = "cpu"

def train_one_epoch(model, train_loader, loss_fn, optimizer):
  model.train()
  train_loss = 0
  train_acc = 0
  for batch in train_loader:

    X = batch['image'].to(device)
    Y = batch['label'].to(device)

    logits = model(X)
    loss = loss_fn(logits, Y)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    train_loss = train_loss + loss.item()
    train_acc = train_acc + (logits.argmax(dim=1) == Y).sum().item() / len(Y)

  train_loss = train_loss / len(train_loader)
  train_acc = train_acc / len(train_loader)
  return train_loss, train_acc * 100

def evaluate(model, val_loader, loss_fn):
  model.eval()
  val_loss = 0
  val_acc = 0
  with torch.inference_mode():
    for batch in val_loader:
      X = batch["image"].to(device)
      Y = batch["label"].to(device)
      logits = model(X)
      loss = loss_fn(logits, Y)

      val_loss = val_loss + loss.item()
      val_acc = val_acc + (logits.argmax(dim=1) == Y).sum().item() / len(Y)

  val_loss = val_loss / len(val_loader)
  val_acc = val_acc / len(val_loader)
  return val_loss, val_acc * 100

def evaluate_test(model, loader):
  correct = 0
  total_images_checked = 0

  model.eval()
  with torch.no_grad():
    for batch in loader:
      images = batch['image'].to(device)
      labels = batch['label'].to(device)
      logits = model(images)
      pred = logits.argmax(dim=1)
      correct = correct + (pred == labels).sum().item()
      total_images_checked = total_images_checked + images.shape[0]

  acc = (correct / total_images_checked) * 100
  return acc, correct

def get_pred(model, loader):
  preds = []
  labels = []

  model.eval()
  with torch.no_grad():
    for batch in loader:
      image = batch['image'].to(device)
      label = batch['label'].to(device)
      labels.append(label.cpu())
      logits = model(image)
      pred = logits.argmax(dim=1)
      preds.append(pred.cpu())
  all_pred = torch.cat(preds)
  all_labels = torch.cat(labels)
  return all_pred, all_labels

def reset_model():
  model = ResNet18()
  model.load_state_dict(learned_model.state_dict())
  model.fc = nn.Linear(in_features=512, out_features=10)
  model = model.to(device)
  return model


def run(train_loader, val_loader, epochs, seed, save_path):
  torch.manual_seed(seed)
  model = reset_model()
  optimizer = torch.optim.Adam(model.parameters(), lr=0.0001)
  scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
  loss_fn = nn.CrossEntropyLoss()
  for i in range(epochs):
    train_loss, train_acc = train_one_epoch(model, train_loader, loss_fn, optimizer)
    cv_loss, cv_acc = evaluate(model, val_loader, loss_fn)
    scheduler.step()
    print(f'Epoch{i} Train_loss: {train_loss}, Train_acc: {train_acc}')
    print(f'Epoch{i} Vall_loss: {cv_loss}, Vall_acc: {cv_acc}')
  torch.save(model.state_dict(), save_path)
  return model, cv_acc


def reset_tiny(in_channel):
  model = TinyVgg2(in_channel, 64, 10).to(device)
  return model


def run_tiny(train_loader, in_channel, val_loader, epoch, seed, lr, save_path):
  torch.manual_seed(seed)
  model = reset_tiny(in_channel)
  optimizer = torch.optim.Adam(model.parameters(), lr=lr)
  scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epoch)
  loss_fn = nn.CrossEntropyLoss()
  for i in range(epoch):
    train_loss, train_acc = train_one_epoch(model, train_loader, loss_fn, optimizer)
    vall_loss, vall_acc = evaluate(model, val_loader, loss_fn)
    scheduler.step()
    print(f'Epoch{i} Train_loss: {train_loss}, Train_acc: {train_acc} and the lr is {lr}')
    print(f'Epoch{i} Vall_loss: {vall_loss}, Vall_acc: {vall_acc} and the lr is {lr}')
  torch.save(model.state_dict(), save_path)
  return model, vall_acc