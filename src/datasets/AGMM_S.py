from typing import Optional

import torch
from torch import nn
from torch.utils.data import Dataset


class AGMM_STrainDataset(Dataset):
    def __init__(
        self,
        user_seq,
        img_emb: Optional[torch.Tensor],
        text_emb: Optional[torch.Tensor],
        gen_img,
        query_text,
        num_user: int,
        num_item: int,
        max_len: int = 30,
        **kwargs
    ) -> None:
        self.user_seq = [
            [v + 1 for v in seq[:-2]] for seq in user_seq
        ]  # cos 0 is padding
        self.num_user = num_user
        self.num_item = num_item
        self.img_emb = img_emb
        self.text_emb = text_emb
        self.gen_img = gen_img
        self.query_text = query_text
        self.max_len = max_len

    def __len__(self):
        return self.num_user

    def __getitem__(self, index):
        seq = self.user_seq[index]
        labels = seq[1:][-self.max_len :]
        tokens = seq[:-1][-self.max_len :]

        img_emb = []
        gen_img_emb = []
        text_emb = []
        query_emb = []
        neg_gen_img_emb_1 = []
        neg_gen_img_emb_2 = []

        for i in range(len(tokens)):
            gen_img_emb.append(self.gen_img[labels[i] - 1][0])
            neg_gen_img_emb_1.append(self.gen_img[labels[i] - 1][1])
            neg_gen_img_emb_2.append(self.gen_img[labels[i] - 1][2])
            img_emb.append(self.img_emb[tokens[i] - 1])
            text_emb.append((self.text_emb[tokens[i] - 1]))
            query_emb.append(self.query_text[labels[i] - 1])

        mask_len = self.max_len - len(tokens)

        zero_padding1d = nn.ZeroPad1d((mask_len, 0))  # padding left
        zero_padding2d = nn.ZeroPad2d((0, 0, mask_len, 0))  # padding top

        tokens = torch.tensor(tokens, dtype=torch.long)
        labels = torch.tensor(labels, dtype=torch.long)

        tokens = zero_padding1d(tokens)
        labels = zero_padding1d(labels)

        img_emb = zero_padding2d(torch.stack(img_emb))
        text_emb = zero_padding2d(torch.stack(text_emb))
        query_emb = zero_padding2d(torch.stack(query_emb))
        gen_img_emb = zero_padding2d(torch.stack(gen_img_emb))
        neg_gen_img_emb_1 = zero_padding2d(torch.stack(neg_gen_img_emb_1))
        neg_gen_img_emb_2 = zero_padding2d(torch.stack(neg_gen_img_emb_2))

        return (
            tokens,
            labels,
            index,
            img_emb,
            gen_img_emb,
            neg_gen_img_emb_1,
            neg_gen_img_emb_2,
            text_emb,
            query_emb,
        )


class AGMM_SValidDataset(Dataset):
    def __init__(
        self,
        user_seq,
        img_emb: Optional[torch.Tensor],
        text_emb: Optional[torch.Tensor],
        gen_img,
        query_text,
        num_user: int,
        num_item: int,
        max_len: int = 30,
        **kwargs
    ) -> None:
        self.u2seq = [[v + 1 for v in seq[:-2]] for seq in user_seq]  # cos 0 is padding
        self.u2answer = [[v[-2] + 1] for v in user_seq]
        self.num_user = num_user
        self.num_item = num_item
        self.img_emb = img_emb
        self.text_emb = text_emb
        self.gen_img = gen_img
        self.query_text = query_text
        self.max_len = max_len

    def __len__(self):
        return self.num_user

    def __getitem__(self, index):
        seq = self.u2seq[index]
        answer = self.u2answer[index]
        seq = seq[-self.max_len :]

        gen_img_emb = [(self.gen_img[ele - 1][0]) for ele in seq[1:]]
        gen_img_emb.append(self.gen_img[answer[0] - 1][0])
        query_emb = [self.query_text[ele - 1] for ele in seq[1:]]
        query_emb.append(self.query_text[answer[0] - 1])

        text_emb = []
        img_emb = []

        for i in range(len(seq)):
            img_emb.append(self.img_emb[seq[i] - 1])  # item ori img
            text_emb.append(self.text_emb[seq[i] - 1])  # item text emb

        mask_len = self.max_len - len(seq)
        zero_padding1d = nn.ZeroPad1d((mask_len, 0))  # padding left
        zero_padding2d = nn.ZeroPad2d((0, 0, mask_len, 0))  # padding top

        tokens = torch.tensor(seq, dtype=torch.long)
        labels = torch.tensor(answer, dtype=torch.long)
        tokens = zero_padding1d(tokens)
        img_emb = zero_padding2d(torch.stack(img_emb))
        text_emb = zero_padding2d(torch.stack(text_emb))
        query_emb = zero_padding2d(torch.stack(query_emb))
        gen_img_emb = zero_padding2d(torch.stack(gen_img_emb))

        return tokens, labels, index, img_emb, gen_img_emb, text_emb, query_emb


class AGMM_STestDataset(Dataset):
    def __init__(
        self,
        user_seq,
        img_emb: Optional[torch.Tensor],
        text_emb: Optional[torch.Tensor],
        gen_img,
        query_text,
        num_user: int,
        num_item: int,
        max_len: int = 30,
        **kwargs
    ) -> None:
        self.user_seq = [[v + 1 for v in seq[:-2]] for seq in user_seq]
        self.u2val = [[v[-2] + 1] for v in user_seq]
        self.u2answer = [[v[-1] + 1] for v in user_seq]
        self.num_user = num_user
        self.num_item = num_item
        self.img_emb = img_emb
        self.text_emb = text_emb
        self.gen_img = gen_img
        self.query_text = query_text
        self.max_len = max_len

    def __len__(self):
        return self.num_user

    def __getitem__(self, index):
        seq = self.user_seq[index] + self.u2val[index]
        answer = self.u2answer[index]
        seq = seq[-self.max_len :]

        gen_img_emb = [
            (self.gen_img[ele - 1][0]) for ele in seq[1:]
        ]  # cos 0 is padding
        gen_img_emb.append(self.gen_img[answer[0] - 1][0])

        query_emb = [self.query_text[ele - 1] for ele in seq[1:]]
        query_emb.append(self.query_text[answer[0] - 1])

        img_emb = []
        text_emb = []

        for i in range(len(seq)):
            img_emb.append(self.img_emb[seq[i] - 1])
            text_emb.append(self.text_emb[seq[i] - 1])

        mask_len = self.max_len - len(seq)
        # padding
        zero_padding1d = nn.ZeroPad1d((mask_len, 0))
        zero_padding2d = nn.ZeroPad2d((0, 0, mask_len, 0))

        tokens = torch.tensor(seq, dtype=torch.long)
        labels = torch.tensor(answer, dtype=torch.long)
        tokens = zero_padding1d(tokens)
        img_emb = zero_padding2d(torch.stack(img_emb))
        text_emb = zero_padding2d(torch.stack(text_emb))
        query_emb = zero_padding2d(torch.stack(query_emb))
        gen_img_emb = zero_padding2d(torch.stack(gen_img_emb))

        return tokens, labels, index, img_emb, gen_img_emb, text_emb, query_emb
