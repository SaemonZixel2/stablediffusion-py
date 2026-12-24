# stablediffusion-py
My universals StableDiffusion scripts

## img_gen.py
Universal script. It searches for all files starting with "img_gen-" and having a ".json" extension in the current folder, reads generation parameters, and generates images.

Requires:
* PyTorch, diffusers, PIL
* Compel - https://github.com/damian0815/compel
* LongCLIP-336 - https://huggingface.co/BeichenZhang/LongCLIP-L-336px
