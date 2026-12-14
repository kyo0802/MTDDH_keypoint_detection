from grader import load_once, DEVICE


def predict(image_path, image):
    objects = []

    # ======================== 預測程式：開始 ========================
    import cv2
    import torch

    # 載入你的模型
    def load_my_model():
        import torchvision
        net = torchvision.models.resnet18(weights=None)
        net.fc = torch.nn.Sequential(torch.nn.Linear(net.fc.in_features, 16), torch.nn.Sigmoid())
        net.load_state_dict(torch.load("model.pth", map_location=DEVICE)) 
        return net.to(DEVICE).eval()

    model = load_once(load_my_model)

    #前處理（和訓練時相同）
    h, w = image.shape[:2]
    size = 512                                                    
    x = cv2.resize(image, (size, size))[:, :, ::-1] / 255.0       
    x = (x - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]       
    x = torch.tensor(x.transpose(2, 0, 1), dtype=torch.float32)[None].to(DEVICE)

    # 推論流程
    with torch.no_grad():
        out = model(x)[0].cpu().numpy().reshape(4, 2, 2)
    classes = [0, 0, 1, 1]
    for k in range(4):
        objects.append({
            "cls": classes[k],
            "keypoints": [[float(px * w), float(py * h)] for px, py in out[k]],
            "conf": 1.0,
        })
    # ======================== 預測程式：結束 ========================

    return objects          #固定，不要修改
