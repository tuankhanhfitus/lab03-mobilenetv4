# Paper notes Â· DÆ°Æ¡ng ChÃ¢u PhÃ¡t (24127480)

Pháº§n phÃ¢n tÃ­ch paper vÃ  kiáº¿n trÃºc Ä‘Ã£ Ä‘Æ°á»£c bÃ n giao:

- [Pháº§n phÃ¢n tÃ­ch paper vÃ  kiáº¿n trÃºc cá»§a DÆ°Æ¡ng ChÃ¢u PhÃ¡t](../reports/ieee/sections/phat-theory.tex).

## Ná»™i dung Ä‘Ã£ chuáº©n bá»‹

- ThÃ´ng tin trÃ­ch dáº«n MobileNetV4, ECCV 2024, DOI vÃ  nguá»“n tra cá»©u háº¡ng CORE.
- Introduction, Related Work, sÆ¡ Ä‘á»“ MobileNetV4-Conv-Small, giáº£i thÃ­ch UIB, Mobile MQA, NAS vÃ  distillation.
- Äá»‘i chiáº¿u luá»“ng tensor vá»›i mÃ£ tham chiáº¿u timm Ä‘Æ°á»£c liÃªn káº¿t tá»›i commit cá»¥ thá»ƒ.
- CÃ¡c káº¿t quáº£ tham chiáº¿u cá»§a paper vÃ  cáº¥u hÃ¬nh Ä‘Ã¡nh giÃ¡ bÃ n giao cho LÃª VÄƒn Quá»‘c KhÃ¡nh (24127418).
- Thuáº­t ngá»¯ váº¥n Ä‘Ã¡p, danh sÃ¡ch kiá»ƒm tra khi ghÃ©p bÃ¡o cÃ¡o IEEE vÃ  tÃ i liá»‡u tham kháº£o.

## Má»‘c Ä‘á»‘i chiáº¿u vÃ  bÃ n giao baseline

- Paper: *MobileNetV4: Universal Models for the Mobile Ecosystem*, ECCV 2024, DOI: https://doi.org/10.1007/978-3-031-73661-2_5.
- Má»‘c tÃ¡c giáº£: Báº£ng 6, MNv4-Conv-S, ImageNet-1K Top-1 **73,8%** á»Ÿ 224 Ã— 224. Kiáº¿n trÃºc táº¡i phá»¥ lá»¥c Báº£ng 11. KhÃ´ng gá»™p vá»›i dÃ²ng **75,5%** cÃ³ distillation bá»• sung á»Ÿ Báº£ng 9.
- Checkpoint Ä‘á» xuáº¥t: `mobilenetv4_conv_small.e2400_r224_in1k` trong timm. DÃ¹ng `resolve_model_data_config` vÃ  `create_transform(..., is_training=False)` Ä‘á»ƒ xÃ¡c nháº­n preprocessing thá»±c táº¿; giá»¯ input 224 khi Ä‘á»‘i chiáº¿u má»‘c nÃªu trÃªn.
- Cháº¥m ImageNet báº±ng Ä‘áº§u ra 1.000 lá»›p, `model.eval()` vÃ  `torch.inference_mode()`. Ghi phiÃªn báº£n thÆ° viá»‡n, revision trá»ng sá»‘, preprocessing, manifest, sá»‘ máº«u, sá»‘ Ä‘Ãºng vÃ  thiáº¿t bá»‹.
- Checkpoint timm lÃ  Ä‘Ã¡nh giÃ¡ tÆ°Æ¡ng Ä‘Æ°Æ¡ng; khÃ´ng kháº³ng Ä‘á»‹nh tÃ¡i láº­p chÃ­nh xÃ¡c trá»ng sá»‘/cÃ´ng thá»©c huáº¥n luyá»‡n cá»§a tÃ¡c giáº£.
- Oxford-IIIT Pet cÃ³ 37 lá»›p, lÃ  Ä‘Ã¡nh giÃ¡ chuyá»ƒn giao khÃ¡c giao thá»©c ImageNet; khÃ´ng so trá»±c tiáº¿p accuracy Pet vá»›i 73,8% cá»§a paper.

## Äá»‘i chiáº¿u vá»›i thá»±c nghiá»‡m cá»§a nhÃ³m

TÃ i liá»‡u nÃ y trÃ¬nh bÃ y cÆ¡ sá»Ÿ lÃ½ thuyáº¿t, khÃ´ng thay tháº¿ log thá»±c nghiá»‡m. Káº¿t quáº£ Ä‘Ã¡nh giÃ¡ ImageNetV2 lÃ  60,96% Top-1; káº¿t quáº£ Pet Ä‘Æ°á»£c bÃ¡o cÃ¡o riÃªng theo 37 lá»›p. Xem [Experimental Setup](baseline.md) vÃ  [Results and Discussion](../reports/random-erasing.md) Ä‘á»ƒ Ä‘á»‘i chiáº¿u cÃ¡c giÃ¡ trá»‹, checkpoint, giao thá»©c vÃ  giá»›i háº¡n cá»§a tá»«ng lÆ°á»£t cháº¡y.

## TÃ i liá»‡u IEEE

Nguá»“n vÃ  báº£n xem trÆ°á»›c cá»§a pháº§n lÃ½ thuyáº¿t náº±m trong [reports/ieee](../reports/ieee/README.md). Ba má»¥c Introduction, Related Work vÃ  Proposed Model/Method trÃ¬nh bÃ y sÆ¡ Ä‘á»“ vector UIB vÃ  Conv-Small, hÃ m máº¥t mÃ¡t, trÃ­ch dáº«n vÃ  pháº¡m vi thá»±c nghiá»‡m.

[BÃ¡o cÃ¡o nhÃ³m](../reports/Lab03_MobileNetV4_IEEE.pdf) Â· [Video demo](../video/Lab03_MobileNetV4_Demo.mp4).

BÃ¡o cÃ¡o nhÃ³m vÃ  káº¿t quáº£ thá»±c nghiá»‡m lÃ  nguá»“n tham chiáº¿u chÃ­nh.

