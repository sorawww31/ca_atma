import marimo

__generated_with = "0.18.4"
app = marimo.App(width="medium")


@app.cell
def _():
    import cv2

    img = cv2.imread(
        "/hpc_share/ce255037/kaggle-project/ca_atma/input/atmacup22/images/Q1-000__side__00__01.jpg"
    )
    return cv2, img


@app.cell
def _(img):
    img.shape
    return


@app.cell
def _(cv2, img):
    import matplotlib.pyplot as plt

    # BGR から RGB に変換
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # 画像の表示
    plt.imshow(img_rgb)
    plt.axis("off")  # 目盛りを消す場合
    plt.show()
    return (plt,)


@app.cell
def _(cv2, plt):
    # import cv2
    img_crop = cv2.imread(
        "/hpc_share/ce255037/kaggle-project/ca_atma/input/atmacup22/train_crops/train/0.jpg"
    )

    img_crop_rgb = cv2.cvtColor(img_crop, cv2.COLOR_BGR2RGB)

    # 画像の表示
    plt.imshow(img_crop_rgb)
    plt.axis("off")  # 目盛りを消す場合
    plt.show()
    return (img_crop,)


@app.cell
def _(img_crop):
    img_crop.shape
    return


@app.cell
def _(cv2, plt):
    img_crop2 = cv2.imread(
        "/hpc_share/ce255037/kaggle-project/ca_atma/input/atmacup22/train_crops/train/380.jpg"
    )

    img_crop2_rgb = cv2.cvtColor(img_crop2, cv2.COLOR_BGR2RGB)

    # 画像の表示
    plt.imshow(img_crop2_rgb)
    plt.axis("off")  # 目盛りを消す場合
    plt.show()
    return (img_crop2,)


@app.cell
def _(img_crop2):
    img_crop2.shape
    return


if __name__ == "__main__":
    app.run()
