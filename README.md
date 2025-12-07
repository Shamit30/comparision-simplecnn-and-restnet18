# Transfer Learning with Simple CNN  
### Using CIFAR-10 Pre-training + Oxford-IIIT Pet (Cat Breeds) Fine-Tuning

This project demonstrates a **two-phase transfer learning pipeline** using PyTorch:

1. **Phase 1** — Train a lightweight CNN on **CIFAR-10**  
2. **Phase 2** — Transfer learned features to classify **cat breeds**  
   from the **Oxford-IIIT Pet Dataset**

The goal is to show that even a **simple convolutional model** can benefit from pre-training when adapting to a related computer vision task.

---

## Project Features

- Custom-built convolutional neural network (SimpleCNN)
- Data augmentation (Random crop, flips, normalization)
- GPU acceleration support
- Training & validation loss tracking
- Confusion matrix visualization
- Transfer learning via:
  - Layer freezing
  - Replacing classification head
  - Fine-tuning final layers
- Uses only lightweight PyTorch components

---

## Datasets Used

| Phase | Dataset | Purpose |
|-------|---------|---------|
| 1 | CIFAR-10 | Base pre-training on 10 object categories |
| 2 | Oxford-IIIT Pet Dataset | Cat breed recognition |

---

## Project Structure

Transfer Learning - Simple CNN
├─ CIS_483_Term_Project_Simple_CNN_Transfer_Learning.ipynb
├─ simple_cnn_pretrained.pt
├─ simple_cnn_cat_recognition_model.pt
└─ README.md


---

## 🛠️ Installation & Setup

### Requirements
```bash
pip install torch torchvision matplotlib scikit-learn
```

Run the Notebook