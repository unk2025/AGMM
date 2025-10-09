import torch
from info_nce import InfoNCE
from src.models import *
from src.utils import AverageMeterSet, absolute_recall_mrr_ndcg_for_ks
from tqdm import tqdm


def train(
    model,
    optimizer,
    dataloader,
    criterion,
    scheduler,
    alpha: float = None,
    beta: float = None,
    device: str = "cpu",
):
    model.train()

    total_loss = 0
    img_loss_list = []
    text_loss_list = []
    L_rec_list = []
    vis_loss = []

    info_nce = InfoNCE(negative_mode="paired")

    with tqdm(dataloader) as t:
        for tokens, labels, *args in t:
            tokens = tokens.to(device)
            labels = labels.to(device)

            if isinstance(model, (AGMM_S)):
                (
                    users,
                    img_emb,
                    gen_img_emb,
                    neg_gen_img_emb_1,
                    neg_gen_img_emb_2,
                    text_emb,
                    qeury_emb,
                ) = args
                users = users.to(device)
                img_emb = img_emb.to(device)
                gen_img_emb = gen_img_emb.to(device)
                neg_gen_img_emb = torch.stack(
                    [neg_gen_img_emb_1, neg_gen_img_emb_2], dim=1
                ).to(device)
                text_emb = text_emb.to(device)
                qeury_emb = qeury_emb.to(device)

            elif isinstance(model, (AGMM)):
                img_emb, gen_img_emb, text_emb, qeury_emb = args
                img_emb = img_emb.to(device)
                gen_img_emb = gen_img_emb.to(device)
                text_emb = text_emb.to(device)
                qeury_emb = qeury_emb.to(device)

            if isinstance(model, (AGMM)):
                (
                    pred_img,
                    pred_text,
                    logits,
                ) = model(tokens, img_emb, text_emb)

                L_cl2_V = clip_loss(pred_img, img_emb, model.logit_scale)
                L_cl2_T = clip_loss(pred_text, text_emb, model.logit_scale)
                L_cl_T = clip_loss(pred_text, qeury_emb, model.logit_scale)
                L_cl_V = clip_loss(pred_img, gen_img_emb, model.logit_scale)

                img_loss_list.append(alpha * L_cl_V + beta * L_cl2_V)
                text_loss_list.append(alpha * L_cl_T + beta * L_cl2_T)

            elif isinstance(model, (AGMM_S)):
                logits, u_vis = model(
                    users, tokens, img_emb, text_emb, gen_img_emb, qeury_emb
                )
                _, seq_len, emb_size = gen_img_emb.shape  # batch, seq_len, dim
                num_neg = neg_gen_img_emb.shape[1]  # num of non_selected_images

                # [batch, dim] → [n, dim] → [batch*seq_len, dim]
                query = u_vis.unsqueeze(1).expand(-1, seq_len, -1).reshape(-1, emb_size)

                # [batch, seq_len, dim] → [batch*seq_len, dim]
                positive_key = gen_img_emb.reshape(-1, emb_size)

                # [batch, num_neg, seq_len, dim] → [batch, seq_len, num_neg, dim] → [batch*seq_len, num_neg, dim]
                negative_keys = neg_gen_img_emb.permute(0, 2, 1, 3).reshape(
                    -1, num_neg, emb_size
                )
                vis_loss.append(info_nce(query, positive_key, negative_keys))

            L_rec = criterion(logits.view(-1, logits.size(-1)), labels.view(-1))
            L_rec_list.append(L_rec)

            if isinstance(model, (AGMM)):
                contra_loss = img_loss_list[-1] + text_loss_list[-1]
                loss = L_rec_list[-1] + contra_loss
            elif isinstance(model, (AGMM_S)):
                loss = L_rec_list[-1] + vis_loss[-1]

            if isinstance(model, (AGMM)):
                t.set_postfix({"loss": loss.item()})
            else:
                t.set_postfix(
                    {"loss": loss.item(), "infoNCE_loss": vis_loss[-1].item()}
                )
            total_loss += loss.item()

            model.zero_grad()
            loss.backward()
            optimizer.step()

    if scheduler is not None:
        scheduler.step()

    return (
        total_loss / len(dataloader),
        torch.mean(torch.tensor(img_loss_list)),
        torch.mean(torch.tensor(text_loss_list)),
        torch.mean(torch.tensor(L_rec_list)),
    )


import time


def eval(
    model,
    dataloader,
    device: str = "cpu",
):
    model.eval()

    def _update_meter_set(meter_set, metrics):
        for k, v in metrics.items():
            meter_set.update(k, v)

    def _update_dataloader_metrics(tqdm_dataloader, meter_set):
        description_metrics = ["N%d" % k for k in [1, 10, 20]] + [
            "R%d" % k for k in [1, 10, 20]
        ]
        description = "Eval: " + ", ".join(s + " {:.4f}" for s in description_metrics)
        description = description.format(
            *(meter_set[k].avg for k in description_metrics)
        )
        tqdm_dataloader.set_description(description)

    average_meter_set = AverageMeterSet()

    with torch.no_grad():
        with tqdm(dataloader) as t:
            for tokens, labels, *args in t:
                tokens = tokens.to(device)
                labels = labels.to(device)

                if isinstance(model, (AGMM_S)):
                    (
                        users,
                        img_emb,
                        gen_img_emb,
                        text_emb,
                        qeury_emb,
                    ) = args
                    users = users.to(device)
                    img_emb = img_emb.to(device)
                    gen_img_emb = gen_img_emb.to(device)
                    text_emb = text_emb.to(device)
                    qeury_emb = qeury_emb.to(device)

                elif isinstance(model, (AGMM)):
                    img_emb, gen_img_emb, text_emb, qeury_emb = args
                    img_emb = img_emb.to(device)
                    gen_img_emb = gen_img_emb.to(device)
                    text_emb = text_emb.to(device)
                    qeury_emb = qeury_emb.to(device)

                if isinstance(model, (AGMM)):
                    (_, _, logits) = model(tokens, img_emb, text_emb)

                elif isinstance(model, (AGMM_S)):
                    logits, _ = model(
                        users, tokens, img_emb, text_emb, gen_img_emb, qeury_emb
                    )

                logits = logits[:, -1, :]
                labels = labels.squeeze()

                if isinstance(model, (AGMM)):
                    for u, i in enumerate(tokens):
                        logits[u, i] = -1e9  # remove train
                    logits[:, 0] = -1e9  # remove padding index

                metrics = absolute_recall_mrr_ndcg_for_ks(logits, labels)
                _update_meter_set(average_meter_set, metrics)
                _update_dataloader_metrics(t, average_meter_set)

    average_metrics = average_meter_set.averages()

    return average_metrics
