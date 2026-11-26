# CM-GAN for Image Inpainting 
![teaser](figures/3241.jpg)
![teaser](figures/405.jpg)
![teaser](figures/2946.jpg)
![teaser](figures/caption.png)


The official repo for **CM-GAN** (**C**ascaded **M**odulation **GAN**) for Image Inpainting. We introduce a new cascaded modulation design that cascades global modulation with spatial adaptive modulation for better hole filling. We also introduce an object-aware training scheme to facilitate better object removal. CM-GAN significantly improves the existing state-of-the-art methods both qualitatively and quantitatively. The online demo will be released soon.

<!-- ## Example
![teaser](figures/teaser.gif) -->

## Method
We propose cascaded modulation GAN (CM-GAN) with a new modulation design that cascades global modulation with spatial adaptive modulation. To enable this, we also design a new spatial modulation scheme that is compatible to the state-of-the-art GANs ([StyleGAN2](https://github.com/NVlabs/stylegan2-ada-pytorch) and [StyleGAN3](https://github.com/NVlabs/stylegan3)) with weight demodulation. We additionally propose an object-aware training scheme that generates more realistic masks to facilitate the real object removal use case. 
![teaser](figures/framework.png)

## Comparisons
CM-GAN reconstructs **better textures**
![teaser](figures/193.jpg)
![teaser](figures/664.jpg)
![teaser](figures/2902.jpg)
![teaser](figures/Places365_val_00020862.png)
![teaser](figures/Places365_val_00028010.png)
![teaser](figures/Places365_val_00014099.png)
![teaser](figures/caption.png)
<!-- ![teaser](figures/493_thick.jpg) -->

**better global structure**
![teaser](figures/3241.jpg)
![teaser](figures/742.jpg)
![teaser](figures/Places365_val_00025577.png)
![teaser](figures/Places365_val_00025090.png)
![teaser](figures/6013.jpg)
![teaser](figures/Places365_val_00020151.png)
![teaser](figures/Places365_val_00027012.png)
![teaser](figures/Places365_val_00022189.png)
![teaser](figures/Places365_val_00022376.png)
![teaser](figures/caption.png)

and **better object boundaries**.
![teaser](figures/824.jpg)
![teaser](figures/1340.jpg)
![teaser](figures/14.jpg)
![teaser](figures/Places365_val_00025613.png)
![teaser](figures/Places365_val_00029029.png)
![teaser](figures/caption.png)


## Results
CM-GAN achieves better FID, LPIPS, U-IDS and P-IDS scores.
![teaser](figures/table.png)

<!-- ## Demo
Our inpainting interface suppports interactive selection and removal of distractors. We thank [Qing Liu](https://qliu24.github.io/) for building the nice demo.
![teaser](figures/demo1.gif) -->


## Dataset

### Format of Panoptic Annotation
The panoptic annotation of each image is represented by a ```png``` image and a ```json``` file. The png image saves the ```id``` of each segment, and JSON file saves ```category_id```, ```isthing``` of id. ```Isthing``` represents whether the segment is a thing/stuff. To know more details about the data format, please run the following python script
```python
from detectron2.data import MetadataCatalog 
panoptic_metadata = MetadataCatalog.get('coco_2017_val_panoptic_separated')
```
and refer to [the demo script](#Code-for-On-the-fly-Object-aware-Mask-Generation), which provides a detailed example on how to generate object-aware masks from the panoptic annotations. The metadata ```panoptic_metadata``` is also saved at ```mask_generator/_panoptic_metadata.txt```


## Code for On-the-fly Object-aware Mask Generation
The ```mask_generator/mask_generator.py``` contains the class and example for on-the-fly object-aware mask generation. Please run
```console
cd mask_generator
python mask_generator.py
```
to generate a random mask and the masked image, which are save to ```mask_generator/output_mask.png``` and ```mask_generator/output_masked_image.png```, respectively. An visual example is shown below:
![mask_example](figures/generated_mask_example.png)
Note that we use 4 object masks only for illstration and the full object mask dataset is from [PriFill, ECCV'20](https://arxiv.org/abs/2005.11742).

