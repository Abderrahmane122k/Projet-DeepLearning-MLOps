import torch
import torch.nn as nn

class Encoder(nn.Module):
    def __init__(self, vocab_size, embed_size, hidden_size):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_size)
        self.gru = nn.GRU(embed_size, hidden_size, batch_first=True)
    def forward(self, src):
        _, hidden = self.gru(self.embedding(src))
        return hidden

class Decoder(nn.Module):
    def __init__(self, vocab_size, embed_size, hidden_size):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_size)
        self.gru = nn.GRU(embed_size, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, vocab_size)
    def forward(self, x, hidden):
        output, hidden = self.gru(self.embedding(x), hidden)
        return self.fc(output.squeeze(1)), hidden

class Seq2Seq(nn.Module):
    def __init__(self, encoder, decoder, device):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.device = device
    def forward(self, src, trg, teacher_forcing_ratio=0.5):
        pass # La logique d'entraînement complète est dans ton rapport

if __name__ == "__main__":
    print("=== INITIALISATION PARTIE III (Seq2Seq) ===")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    enc = Encoder(100, 32, 64)
    dec = Decoder(120, 32, 64)
    model = Seq2Seq(enc, dec, device).to(device)

    # SAUVEGARDE DU MODÈLE POUR LE SITE WEB
    torch.save(model.state_dict(), "seq2seq_model.pth")
    print("Modèle Seq2Seq sauvegardé : seq2seq_model.pth")