# https://github.com/gowerrobert/matsign/blob/main/matsign/gradients.py

from contextlib import nullcontext
from dataclasses import dataclass
from itertools import islice
from typing import final

import torch
from transformers import AutoConfig, AutoTokenizer, AutoModelForCausalLM, GPT2Config, GPT2LMHeadModel

from data import load_data  # Import the data loading function


class GradientStream:
    """
    Generator function to yield gradients from the model.

    Parameters
    ----------
    model : torch.nn.Module
        The GPT-2 model.
    tokenizer : transformers.PreTrainedTokenizer
        The tokenizer for the model.
    dataloader : DataLoader
        The DataLoader for the dataset.
    max_batch: int, optional
        The maximum number of batches to process. If None, all batches in the dataloader are processed.

    Yields
    ------
    torch.Tensor
        Gradients of the model parameters.
    """

    def __init__(self, model, tokenizer, dataloader, filter_fun=lambda _: True, max_batches=None, loss_precision: str = None):
        self.model = model
        self.tokenizer = tokenizer
        self.dataloader = dataloader
        self.filter_fun = filter_fun
        self.max_batches = max_batches
        if loss_precision:
            self.loss_context = torch.autocast(device_type=self.model.device.type, dtype=dict(bfloat16=torch.bfloat16, float16=torch.float16, float32=torch.float32, float64=torch.float64)[loss_precision])
        else:
            self.loss_context = nullcontext()

    def __iter__(self):
        self.model.train()
        for batch in islice(self.dataloader, self.max_batches):
            # Tokenize the input text
            inputs = self.tokenizer(batch['text'], return_tensors="pt", padding=True, truncation=True).to(next(self.model.parameters()).device)
            with self.loss_context:
                outputs = self.model(**inputs, labels=inputs["input_ids"])
                loss = outputs.loss
            loss.backward()  # Compute gradients

            for name, param in filter(self.filter_fun, self.model.named_parameters()):
                if param.grad is not None and param.ndim >= 2:  # must be matrix. 3 because batch dimension
                    yield name, param.grad

            self.model.zero_grad()  # Reset gradients after processing

    def __len__(self):
        # TODO: incorporate the max_batches cap into the dataset itself, don't do it here. then restore `for batch in tqdm(dataloader):`
        num_batches = min(self.max_batches, len(self.dataloader)) if self.max_batches is not None else len(self.dataloader)
        return num_batches * len(list(filter(self.filter_fun, self.model.named_parameters())))


@final
class CustomGPT2ModelAndTokenizer:
    def __init__(self, gpt2config: GPT2Config):
        print(f"Using custom GPT-2 configuration")
        self.model = GPT2LMHeadModel(gpt2config)
        self.tokenizer = AutoTokenizer.from_pretrained("gpt2")  # Default tokenizer for GPT-2
        self.tokenizer.pad_token = self.tokenizer.eos_token


@final
class NamedGPT2ModelAndTokenizer:
    def __init__(self, model_name: str, random_init: bool):
        if random_init:
            print(f"Initializing model randomly: {model_name}")
            self.model = GPT2LMHeadModel(AutoConfig.from_pretrained(model_name, device_map="auto"))
        else:
            print(f"Loading model: {model_name}")
            self.model = AutoModelForCausalLM.from_pretrained(model_name, device_map="auto")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.tokenizer.pad_token = self.tokenizer.eos_token


@dataclass
class TrainingData:
    batch_size: int
    max_length: int
    dataname: str
    num_epochs: int = 1  # TODO: currently not used


class GPT2GradientStream(GradientStream):
    def __init__(self, gpt_model: CustomGPT2ModelAndTokenizer | NamedGPT2ModelAndTokenizer, training_params: TrainingData, include_layers: list[str] | None = None, exclude_layers: list[str] = ["transformer.wte.weight", "transformer.wpe.weight"], verbose=True, loss_precision: str = None):
        self.include = include_layers
        self.exclude = set(exclude_layers)
        if self.include:
            self.include = set(self.include)
            if (self.include & self.exclude):
                raise ValueError(f"Include and exclude layers should not overlap at: {list(self.include & self.exclude)}")

        # Load the model and tokenizer
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if verbose: print(f"Using device: {device}")

        model = gpt_model.model.to(device)
        tokenizer = gpt_model.tokenizer
        # Print model details
        num_layers = len([name for name, _ in model.named_parameters() if "weight" in name and "h." in name])
        total_params = sum(p.numel() for p in model.parameters())
        if verbose: print(f"Number of torch layers: {num_layers}")  # this is the number of torch layers. not the number of transformer blocks
        if verbose: print(f"Total number of parameters: {total_params}")

        # Print number of linear layers
        num_linear_layers = len(list(filter(self.filter_layers, model.named_parameters())))
        if verbose: print(f"Number of layers for experiment: {num_linear_layers}")

        # Load dataset
        train_dataloader, _ = load_data(training_params.dataname, training_params.batch_size)

        super().__init__(model, tokenizer, train_dataloader, filter_fun=self.filter_layers, max_batches=training_params.max_length, loss_precision=loss_precision)

    def filter_layers(self, name_param):
        """
        Filter function to select specific layers from the model.
        """
        name, param = name_param
        return (
            ((self.include is None) or (any(incl in name for incl in self.include)))
            and (param.ndim >= 2)
            and ("weight" in name)
            and (
                (self.exclude is None)
                or (not any(excl in name for excl in self.exclude))
            )
        )