# Import the necessary libraries
import os
import torch
import pickle
from PIL import Image
from torchvision import transforms
from Foodimg2Ing.model import get_model
from Foodimg2Ing.utils.output_utils import prepare_output
from Foodimg2Ing import app
from Foodimg2Ing.args import get_parser
import time

def output(uploadedfile):
    # Directory setup
    data_dir = os.path.join(app.root_path, 'data')

    # Device setup (GPU/CPU)
    use_gpu = True
    device = torch.device('cuda' if torch.cuda.is_available() and use_gpu else 'cpu')
    map_loc = None if torch.cuda.is_available() and use_gpu else 'cpu'

    # Loading vocabulary files
    ingrs_vocab = pickle.load(open(os.path.join(data_dir, 'ingr_vocab.pkl'), 'rb'))
    vocab = pickle.load(open(os.path.join(data_dir, 'instr_vocab.pkl'), 'rb'))
    ingr_vocab_size = len(ingrs_vocab)
    instrs_vocab_size = len(vocab)

    # Parsing arguments and loading model
    args = get_parser()
    args.maxseqlen = 15
    args.ingrs_only = False
    model = get_model(args, ingr_vocab_size, instrs_vocab_size)

    # Load pre-trained model
    model_path = os.path.join(data_dir, 'modelbest.ckpt')
    model.load_state_dict(torch.load(model_path, map_location=map_loc))
    model.to(device)
    model.eval()
    model.ingrs_only = False
    model.recipe_only = False

    # Image transformation setup
    transf_list_batch = [
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
    ]
    to_input_transf = transforms.Compose(transf_list_batch)

    # Image transformations
    img = Image.open(uploadedfile)  # Use PIL to open the image
    transf_list = [transforms.Resize(256), transforms.CenterCrop(224)]
    transform = transforms.Compose(transf_list)
    image_transf = transform(img)
    image_tensor = to_input_transf(image_transf).unsqueeze(0).to(device)

    # Generating output
    title, ingredients, recipe = [], [], []
    greedy = [True, False]
    beam = [-1, -1]
    temperature = 1.0
    numgens = len(greedy)

    for i in range(numgens):
        with torch.no_grad():
            outputs = model.sample(image_tensor, greedy=greedy[i], temperature=temperature, beam=beam[i])
            ingr_ids = outputs['ingr_ids'].cpu().numpy()
            recipe_ids = outputs['recipe_ids'].cpu().numpy()

            outs, valid = prepare_output(recipe_ids[0], ingr_ids[0], ingrs_vocab, vocab)
            if valid['is_valid']:
                title.append(outs['title'])
                ingredients.append(outs['ingrs'])
                recipe.append(outs['recipe'])
            else:
                title.append("Not a valid recipe!")
                recipe.append(f"Reason: {valid['reason']}")

    return title, ingredients, recipe
