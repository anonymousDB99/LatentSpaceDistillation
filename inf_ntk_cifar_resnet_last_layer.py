import torch
import torch.nn as nn
import torch.optim as optim
import gpytorch
from torchvision import datasets, transforms
from torchvision.utils import make_grid
from torch.utils.data import DataLoader, TensorDataset, random_split
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
import time
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
from scipy.interpolate import griddata
from scipy.interpolate import Rbf
from ntk_1 import NTK
from ntk_numpy import NTK as NTK_NUMPY
from nngp import NNGP
from nngp_numpy import NNGP as NNGP_NUMPY
from torch_kmeans import KMeans
from dppy.finite_dpps import FiniteDPP
from adabelief_pytorch import AdaBelief
from inf_ntk import InfNTK
from resnet import ResNet18, ResNet18Decoder  # https://github.com/ma-xu/TSNE
# from classes.resnet_using_light_basic_block_decoder import LightDecoder as Decoder, LightBasicBlockDec as BasicBlockDec



torch.manual_seed(10)
LATENT_DIM = 64
RESNET_LAST_DIM = 512

#CIFAR10 classes
classes = ('plane', 'car', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck')

# https://stackoverflow.com/questions/66678052/how-to-calculate-the-mean-and-the-std-of-cifar10-data
def load_data(batch_size=256):
    transform = transforms.Compose([
        transforms.ToTensor(),
        # transforms.RandomResizedCrop(size=(28,28),antialias=True),
        # transforms.RandomHorizontalFlip(p=0.5),
        # transforms.Normalize((0.49139968, 0.48215827, 0.44653124), (0.24703233, 0.24348505, 0.26158768))
        transforms.Normalize((0.5, ), (0.5,))  
    ])
    dataset = datasets.CIFAR10(root='./data', train=True, download=True, transform=transform)
    train_data, test_data = random_split(dataset, [0.95, 0.05])
    train_dataloader = DataLoader(train_data, batch_size=batch_size, shuffle=True)
    # test_dataloader = DataLoader(test_data, batch_size=len(test_data), shuffle=False)

    test_indices = list(range(0,len(test_data)))
    test_subset = torch.utils.data.Subset(test_data, test_indices[:5000])
    test_dataloader = DataLoader(test_subset, batch_size=len(test_subset), shuffle=False)

    num_classes = len(dataset.classes)
    print("Train size : {}".format(len(train_data)))
    print("Num classes : {}".format(len(dataset.classes)))
    num_data = len(train_data)
    
    return train_dataloader, test_dataloader, num_data, num_classes



# --- Neural Network with Soft Labels ---
class SimpleNNSoft(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(SimpleNNSoft, self).__init__()
        self.fc = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, output_dim),
            nn.Softmax(dim=-1)
        )
    def forward(self, x):
        return self.fc(x)


# --- Neural Network with Hard Labels ---
class SimpleNNHard(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(SimpleNNHard, self).__init__()
        self.fc = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, output_dim),
        )
    def forward(self, x):
        return self.fc(x)



# Modified SparseGPR that uses the autoencoder for inducing points.
# (Note: latent_dim is re-set to 10 internally in your original code;
# here we pass it from the hyperparameters so that it matches the autoencoder.)
class LatentSparseGPR(gpytorch.models.ApproximateGP):
    def __init__(self, inducing_points, latent_dim, num_classes):
        variational_distribution = gpytorch.variational.CholeskyVariationalDistribution(
            inducing_points.size(-2), batch_shape=torch.Size([latent_dim])
        )
        variational_strategy = gpytorch.variational.LMCVariationalStrategy(
            gpytorch.variational.VariationalStrategy(
                self, inducing_points, variational_distribution, learn_inducing_locations=True
            ),
            num_tasks=num_classes,
            num_latents=latent_dim,
            latent_dim=-1
        )
        super(LatentSparseGPR, self).__init__(variational_strategy)
        self.num_classes = num_classes
        self.mean_module = gpytorch.means.ConstantMean(batch_shape=torch.Size([latent_dim]))
        # self.covar_module = gpytorch.kernels.ScaleKernel(
        #     gpytorch.kernels.RBFKernel(batch_shape=torch.Size([latent_dim])),
        #     batch_shape=torch.Size([latent_dim])
        # )
        # self.covar_module = NTK()
        # self.covar_module = NNGP()
        self.covar_module = gpytorch.kernels.RBFKernel(batch_shape=torch.Size([latent_dim])) + InfNTK(batch_shape = torch.Size([latent_dim]),depth=1)
        # self.covar_module = gpytorch.kernels.MaternKernel(nu=0.5,batch_shape=torch.Size([latent_dim])) + InfNTK(batch_shape = torch.Size([latent_dim]),depth=1)

    def forward(self, x):
        mean_x = self.mean_module(x)
        covar_x = self.covar_module(x, output_dim=self.num_classes)
        return gpytorch.distributions.MultivariateNormal(mean_x, covar_x)


def train_autoencoder(autoencoder, dataloader, num_epochs=50, lr=1e-3):
    ae_optimizer = optim.AdamW(autoencoder.parameters(), lr=lr, weight_decay=1e-5)
    # scheduler = optim.lr_scheduler.StepLR(ae_optimizer, step_size=3000, gamma=0.1)
    loss_fn = nn.CrossEntropyLoss()
    ae_losses = []
    learned_features = []
    labels = []
    for epoch in tqdm(range(num_epochs)):
        autoencoder.train()
        # scheduler.step()
        total = 0
        correct = 0
        for batch, (train_x, train_y) in enumerate(dataloader):
            ae_optimizer.zero_grad()
            # Flatten images
            # train_x = torch.nn.functional.normalize(train_x) # Restricting to the unit hypersphere
            # train_x = train_x.view(train_x.size(0), -1)
            train_x = train_x.to(torch.float32).cuda()
            train_y = train_y.cuda()
            feat, output = autoencoder(train_x)
            learned_features.append(feat)
            labels.append(train_y)
            loss = loss_fn(output, train_y)
            loss.backward()
            ae_optimizer.step()
            ae_losses.append(loss.item())
            _, pred = output.max(1)
            total += train_y.size(0)
            correct += pred.eq(train_y).sum().item()
        if epoch % 1 == 0:
            # print(f"AE Epoch {epoch}: Loss: {loss.item():.4f}")
            print(f"AE Epoch {epoch}: Loss: {ae_losses[-1]:.4f}, Acc : {correct/total}")
    return ae_losses, learned_features, labels

def train_decoder(decoder, decoder_dataloader, num_epochs=20, lr=1e-3):
    dec_optimizer = optim.AdamW(decoder.parameters(), lr=lr)
    # scheduler = optim.lr_scheduler.StepLR(dec_optimizer, step_size=500, gamma=0.1)
    loss_fn = nn.MSELoss()
    dec_losses = []

    for epoch in tqdm(range(num_epochs)):
        decoder.train()
        # scheduler.step()

        for batch, (latent_x, train_x) in enumerate(decoder_dataloader):
            dec_optimizer.zero_grad()
            latent_x = latent_x.to(torch.float32).cuda()
            decoded_img = decoder(latent_x)
            decoded_img = (decoded_img*0.5) + 0.5
            decoded_image = torch.clamp(decoded_img, 0.0, 1.0)
            train_x = train_x.to(torch.float32).cuda()
            loss = loss_fn(decoded_img, train_x)
            loss.backward()
            dec_optimizer.step()
            dec_losses.append(loss.item())

        if epoch % 10 == 0:
            print(f"Decoder Epoch {epoch}: Loss: {dec_losses[-1]:.4f}")

    return

# randomly sample the same number of points from each class
# def per_class_inducing_points(inducing_size, latent_x_list_tensor, labels_list_tensor, num_classes, autoencoder):
#     if inducing_size%num_classes != 0:
#         raise ValueError(f'Number of inducing points {inducing_size} must be divisible by the number of classes {num_classes}.')
#     num_points_per_class = inducing_size // num_classes
#     unique_classes = torch.unique(labels_list_tensor)
    
#     inducing_points_list = []
#     inducing_labels_list = []

#     for c in unique_classes:
#         class_points = latent_x_list_tensor[np.where(labels_list_tensor == c)[0]]
#         print("Class points shape : ", class_points.size())
#         if num_points_per_class > 1:
#             # class_points = class_points[None,:,:]
            
#             class_points = class_points.detach().cpu()
#             # ind = np.random.choice(np.where(labels_list_tensor == c)[0], num_points_per_class, replace=False)
#             ind = torch.randperm(len(class_points))[:num_points_per_class]
#             sampled_points = class_points[ind,:]
#             inducing_points_list.extend(sampled_points)
#             inducing_labels_list.extend([c]*num_points_per_class)
#         else:
#             inducing_points_list.extend(class_points.mean(0))
#             inducing_labels_list.extend([c])

#     return torch.from_numpy(np.array(inducing_points_list)), torch.from_numpy(np.array(inducing_labels_list))


# #  sample the same number of points from each class : each point is a cluster center for the given class/subclass
# def per_class_inducing_points(inducing_size, latent_x_list_tensor, labels_list_tensor, num_classes, autoencoder):
#     if inducing_size%num_classes != 0:
#         raise ValueError(f'Number of inducing points {inducing_size} must be divisible by the number of classes {num_classes}.')
#     num_points_per_class = inducing_size // num_classes
#     unique_classes = torch.unique(labels_list_tensor)
    
#     inducing_points_list = []
#     inducing_labels_list = []

#     for c in unique_classes:
#         class_points = latent_x_list_tensor[np.where(labels_list_tensor == c)[0]]
#         print("Class points shape : ", class_points.size())
#         if num_points_per_class > 1:
#             class_points = class_points[None,:,:]
#             model = KMeans(init_method='k-means++', tol=0.0001, n_clusters=num_points_per_class)
#             result = model(class_points)
#             class_centers = result.centers
#             inducing_points_list.extend(class_centers.cpu())
#             inducing_labels_list.extend([c]*num_points_per_class)
#         else:
#             inducing_points_list.extend(class_points.mean(0))
#             inducing_labels_list.extend([c])

#     return torch.from_numpy(np.array(inducing_points_list)), torch.from_numpy(np.array(inducing_labels_list))

#  sample the same number of points from each class : each point is a cluster center for the given class/subclass
def per_class_inducing_points(inducing_size, latent_x_list_tensor, labels_list_tensor, num_classes, autoencoder):
    if inducing_size%num_classes != 0:
        raise ValueError(f'Number of inducing points {inducing_size} must be divisible by the number of classes {num_classes}.')
    num_points_per_class = inducing_size // num_classes
    unique_classes = torch.unique(labels_list_tensor)
    
    inducing_points_list = []
    inducing_labels_list = []

    for c in unique_classes:
        class_points = latent_x_list_tensor[np.where(labels_list_tensor == c)[0]]
        print("Class points shape : ", class_points.size())
        if num_points_per_class > 1:
            # class_points = class_points[None,:,:]
            class_points = class_points.detach().cpu()
            covar_module = gpytorch.kernels.RBFKernel() + InfNTK()
            lazy_covar_matrix = covar_module(class_points) # Returns a RootLinearOperator
            class_kernel = lazy_covar_matrix.to_dense() # Gets the actual tensor for this kernel matrix
            class_kernel = class_kernel.detach().cpu()
            #initial inducing points using DPP sampling
            DPP = FiniteDPP('likelihood', **{'L': class_kernel.numpy()+np.eye(len(class_points))*1e-1})
            DPP.flush_samples()
            DPP.sample_exact_k_dpp(size=num_points_per_class)
            ind = DPP.list_of_samples[0]
            sampled_points = class_points[ind,:]
            inducing_points_list.extend(sampled_points)
            inducing_labels_list.extend([c]*num_points_per_class)
        else:
            inducing_points_list.extend(class_points.mean(0))
            inducing_labels_list.extend([c])

    return torch.from_numpy(np.array(inducing_points_list)), torch.from_numpy(np.array(inducing_labels_list))




def train_gp(latent_gpr, likelihood, gp_dataloader, gp_test_dataloader, num_data,num_epochs=20, lr=1e-2):
    gp_optimizer = optim.AdamW(
    list(latent_gpr.parameters())+list(likelihood.parameters()), 
    lr=lr, 
    weight_decay=1e-5)
    scheduler = optim.lr_scheduler.StepLR(gp_optimizer, step_size=num_epochs, gamma=0.1)
    mll = gpytorch.mlls.VariationalELBO(likelihood, latent_gpr, num_data=num_data)
    gp_losses = []
    best_accuracy = 0

    for epoch in tqdm(range(num_epochs)):
        latent_gpr.train()
        likelihood.train()
        scheduler.step()
        for batch, (latent_x, train_y)in enumerate(gp_dataloader):
            latent_x = latent_x.to(torch.float32).cuda()
            train_y = train_y.cuda()
            gp_optimizer.zero_grad()
            output = latent_gpr(latent_x)
            loss = -mll(output, train_y)
            # loss += nn.CrossEntropyLoss()(likelihood(output).probs.mean(0), train_y)
            loss.backward()
            gp_optimizer.step()
            gp_losses.append(loss.item())


        if epoch % 5 == 0:
            latent_gpr.eval()
            likelihood.eval()
            accuracies = []

            with torch.no_grad():
                for _, (latent_x_test, test_y) in enumerate(gp_test_dataloader):
                    latent_x_test = latent_x_test.to(torch.float32).cuda()
                    test_y = test_y.cuda()
                    output = latent_gpr(latent_x_test)
                    pred_probs = likelihood(output).probs.mean(0)
                    predictions = pred_probs.argmax(-1)
                    # accuracy = (predictions == test_y).float().mean().item()
                    accuracy = (predictions == test_y).float()
                    accuracies.extend(accuracy.cpu())
                    if np.mean(accuracies) > best_accuracy:
                        torch.save(latent_gpr.state_dict(), "models/infntkcifar_dpp_LL64_gpr.pt")
                        torch.save(likelihood.state_dict(), "models/infntkcifar_dpp_LL64_likelihood.pt")
                        best_accuracy = np.mean(accuracies)
            print(f"GP Epoch {epoch}: Loss: {gp_losses[-1]:.4f}, Accuracy: {np.mean(accuracies):.4f}")
        
    return gp_losses, best_accuracy

def train_neural_network(input_dim, train_x, train_y, test_dataloader, num_epochs=500, lr=1e-3):
    # nn_model = SimpleNNSoft(input_dim, 10).cuda()
    nn_model = SimpleNNSoft(LATENT_DIM, 10).cuda()
    nn_optimizer = optim.AdamW(nn_model.parameters(), lr=1e-3, weight_decay=1e-2)
    criterion = nn.KLDivLoss(reduction='batchmean')
    # criterion = nn.CrossEntropyLoss()
    nn_losses = []
    nn_accuracies = []
    best_accuracy = 0.0
    for epoch in range(num_epochs):
        # scheduler.step()
        nn_model.train()
        nn_optimizer.zero_grad()
        outputs = nn_model(train_x)
        # loss = criterion(nn.functional.log_softmax(outputs, dim=1), train_y)
        loss = criterion(torch.log(outputs), train_y)
        # loss = criterion(outputs, train_y)
        loss.backward()
        nn_optimizer.step()
        nn_losses.append(loss.item())

        if (epoch+1) % 10 == 0:
            train_accuracies = []
            nn_model.eval()
            with torch.no_grad():
                for _, (test_x, test_y) in enumerate(test_dataloader):
                    # test_x = torch.nn.functional.normalize(test_x) # Restricting to the unit hypersphere
                    test_x = test_x.view(test_x.size(0), -1)
                    test_x = test_x.cuda()
                    test_y = test_y.cuda()
                    outputs = nn_model(test_x)
                    predictions = outputs.argmax(-1)
                    accuracy = (predictions == test_y).float().mean().item()
                    nn_accuracies.append(accuracy)
                    print(f"Soft NN Epoch {epoch+1}: Loss: {loss.item():.4f}, Test Accuracy: {accuracy:.4f}")
        best_accuracy = max(nn_accuracies) if len(nn_accuracies) else 0.0
    
    return nn_losses, best_accuracy


def train_neural_network_hard(input_dim, train_x, train_y, test_dataloader, num_epochs=500, lr=1e-3):
    # nn_model = SimpleNNSoft(input_dim, 10).cuda()
    nn_model = SimpleNNHard(LATENT_DIM, 10).cuda()
    nn_optimizer = optim.AdamW(nn_model.parameters(), lr=1e-3, weight_decay=1e-2)
    # criterion = nn.KLDivLoss(reduction='batchmean')
    criterion = nn.CrossEntropyLoss()
    nn_losses = []
    nn_accuracies = []
    best_accuracy = 0.0
    for epoch in range(num_epochs):
        # scheduler.step()
        nn_model.train()
        nn_optimizer.zero_grad()
        outputs = nn_model(train_x)
        out_label = outputs.argmax(-1)
        train_label = train_y.argmax(-1)
        loss = criterion(outputs, train_y)
        loss.backward()
        nn_optimizer.step()
        nn_losses.append(loss.item())

        if (epoch+1) % 10 == 0:
            train_accuracies = []
            nn_model.eval()
            with torch.no_grad():
                for _, (test_x, test_y) in enumerate(test_dataloader):
                    # test_x = torch.nn.functional.normalize(test_x) # Restricting to the unit hypersphere
                    test_x = test_x.view(test_x.size(0), -1)
                    test_x = test_x.cuda()
                    test_y = test_y.cuda()
                    outputs = nn_model(test_x)
                    predictions = outputs.argmax(-1)
                    accuracy = (predictions == test_y).float().mean().item()
                    nn_accuracies.append(accuracy)
                    print(f"Hard NN Epoch {epoch+1}: Loss: {loss.item():.4f}, Test Accuracy: {accuracy:.4f}")
        best_accuracy = max(nn_accuracies) if len(nn_accuracies) else 0.0
    
    return nn_losses, best_accuracy


import seaborn as sns

def generate_tsne_cifar10(features, labels, n_components=2, perplexity=30, random_state=42, device="cpu"):
    """
    Generates and plots a t-SNE visualization of CIFAR-10 data using a given PyTorch model.
    """

    features = np.array(features)
    labels = np.array(labels)

    tsne = TSNE(n_components=n_components, perplexity=perplexity, random_state=random_state)
    tsne_results = tsne.fit_transform(features)

    plt.figure(figsize=(10, 8))

    if n_components == 2:
        sns.scatterplot(x=tsne_results[:, 0], y=tsne_results[:, 1], hue=labels, palette=sns.color_palette("muted", len(np.unique(labels))))
        plt.title(f't-SNE visualization of CIFAR-10 features for ResNet embeddings.')
    elif n_components == 3:
        fig = plt.figure(figsize=(10, 8))
        ax = fig.add_subplot(111, projection='3d')
        scatter = ax.scatter(tsne_results[:, 0], tsne_results[:, 1], tsne_results[:, 2], c=labels, cmap=plt.cm.get_cmap("viridis", len(np.unique(labels))))
        ax.set_title(f'3D t-SNE visualization of CIFAR-10 features (perplexity={perplexity})')
        legend1 = ax.legend(*scatter.legend_elements(), title="Classes")
        ax.add_artist(legend1)

    plt.axis('off')
    plt.savefig("cifar/tsne"+str(n_components)+"D_resnet.pdf", bbox_inches='tight', pad_inches=0)
    plt.show()

def imshow(img):
    # img = img / 2 + 0.5     # unnormalize
    npimg = img.numpy()
    plt.imshow(np.transpose(npimg, (1, 2, 0)))
    plt.axis('off')
    plt.savefig("cifar/learned_cifar_images.pdf", bbox_inches='tight', pad_inches=0)
    plt.show()
    plt.close()

def train_neural_network_hard_vanilla(input_dim, train_x, train_y, test_dataloader, num_epochs=500, lr=1e-3):
    # nn_model = SimpleNNSoft(input_dim, 10).cuda()
    nn_model = SimpleNNHard(LATENT_DIM, 10).cuda()
    nn_optimizer = optim.AdamW(nn_model.parameters(), lr=1e-3, weight_decay=1e-2)
    # criterion = nn.KLDivLoss(reduction='batchmean')
    criterion = nn.CrossEntropyLoss()
    nn_losses = []
    nn_accuracies = []
    best_accuracy = 0.0
    for epoch in range(num_epochs):
        # scheduler.step()
        nn_model.train()
        nn_optimizer.zero_grad()
        outputs = nn_model(train_x)
        out_label = outputs.argmax(-1)
        train_label = train_y
        loss = criterion(outputs, train_y)
        loss.backward()
        nn_optimizer.step()
        nn_losses.append(loss.item())

        if (epoch+1) % 10 == 0:
            train_accuracies = []
            nn_model.eval()
            with torch.no_grad():
                for _, (test_x, test_y) in enumerate(test_dataloader):
                    # test_x = torch.nn.functional.normalize(test_x) # Restricting to the unit hypersphere
                    test_x = test_x.view(test_x.size(0), -1)
                    test_x = test_x.cuda()
                    test_y = test_y.cuda()
                    outputs = nn_model(test_x)
                    predictions = outputs.argmax(-1)
                    accuracy = (predictions == test_y).float().mean().item()
                    nn_accuracies.append(accuracy)
                    print(f"Hard NN Epoch {epoch+1}: Loss: {loss.item():.4f}, Test Accuracy: {accuracy:.4f}")
        best_accuracy = max(nn_accuracies) if len(nn_accuracies) else 0.0
    
    return nn_losses, best_accuracy



def main():
    # train_x, train_y = load_data()
    train_dataloader, test_dataloader, num_data, num_classes = load_data()
    train_x, _ = next(iter(train_dataloader))
    train_x = train_x.view(train_x.size(0), -1)
    DIMS = train_x.shape[1]
    print("DIMS : ", DIMS)
    # LATENT_DIM = 16  # Adjust based on experiments
    # decoder = SimpleDecoder(LATENT_DIM, DIMS).cuda()

    # print(f"Training on the full network...")
    # time_full_start = time.time()
    # nn_losses_full, best_accuracy_full = train_full_neural_network(train_dataloader, test_dataloader)
    # time_full_stop = time.time()
    
    autoencoder = ResNet18(num_classes=10).cuda()
    ae_start_time = time.time()
    ae_losses, _, _ = train_autoencoder(autoencoder, train_dataloader, num_epochs=20)
    ae_end_time = time.time()
    print(f"Autoencoder Training Time: {ae_end_time - ae_start_time:.2f} seconds")

    # pca = PCA(n_components=LATENT_DIM)

    #maintain a list of batchwise latent representations
    # latent_x_list_last = []
    latent_x_list = []
    labels_list = []
    # train_list = [] #for training decoder from latent representations

    #for testing
    latent_x_list_test = []
    labels_list_test = []

    with torch.no_grad():
        for _, (train_x, train_y) in enumerate(train_dataloader):
            # train_x = torch.nn.functional.normalize(train_x) # Restricting to the unit hypersphere
            # train_x = train_x.view(train_x.size(0), -1)
            train_x = train_x.to(torch.float32).cuda()
            latent_x, _ = autoencoder(train_x)
            # print(f"Latent X shape : {latent_x.size()}")
            # latent_x = pca.fit_transform(latent_x.cpu().numpy())
            latent_x_list.extend(latent_x.cpu().numpy()) # Last layer embeddings
            labels_list.extend(train_y.cpu())
            # train_list.extend(train_x.cpu().numpy())

    # pca.fit(latent_x_list_last)

    # latent_x_list.extend(pca.transform(latent_x_list_last))


    with torch.no_grad():
        for _, (test_x, test_y) in enumerate(test_dataloader):
            # test_x = torch.nn.functional.normalize(test_x) # Restricting to the unit hypersphere
            # test_x = test_x.view(test_x.size(0), -1)
            test_x = test_x.to(torch.float32).cuda()
            latent_x_test, _ = autoencoder(test_x)
            # latent_x_test = pca.fit_transform(latent_x_test.cpu().numpy())
            # latent_x_test = pca.transform(latent_x_test.cpu().numpy())
            latent_x_list_test.extend(latent_x_test.cpu().numpy())
            labels_list_test.extend(test_y.cpu())


    # generate_tsne_cifar10(latent_x_list, labels_list, n_components=2, perplexity=30, random_state=42, device="cpu")  


    latent_x_list_tensor = torch.from_numpy(np.array(latent_x_list))
    labels_list_tensor = torch.from_numpy(np.array(labels_list))
    print("autoencode output latent_x shape : ", latent_x_list_tensor.size())


    # decoder = ResNet18Decoder().cuda()
    # train_list_tensor = torch.from_numpy(np.array(train_list))
    # decoder_dataset = TensorDataset(latent_x_list_tensor.float(),train_list_tensor.float())
    # decoder_dataloader = DataLoader(decoder_dataset, batch_size=128, shuffle=True)

    # train_decoder(decoder, decoder_dataloader, num_epochs=2500)  # trains the decoder to learn original images from the last layer embeddings


    latent_x_list_test_tensor = torch.from_numpy(np.array(latent_x_list_test))
    labels_list_test_tensor = torch.from_numpy(np.array(labels_list_test))

    gp_dataset = TensorDataset(latent_x_list_tensor.float(), labels_list_tensor)
    gp_dataloader = DataLoader(gp_dataset, batch_size=128, shuffle=True)

    gp_test_dataset = TensorDataset(latent_x_list_test_tensor.float(), labels_list_test_tensor)
    gp_test_dataloader = DataLoader(gp_test_dataset, batch_size=5000, shuffle=False)


   
    gp_iterations = [0]
    inducing_sizes = [500]  # Adjust number of inducing points
    for iteration in gp_iterations:
        if iteration > 0 :
            for inducing_size in inducing_sizes:
                inducing_points, inducing_labels = per_class_inducing_points(inducing_size, latent_x_list_tensor, labels_list_tensor, num_classes, autoencoder)

                inducing_points = inducing_points.cuda()
                inducing_labels = inducing_labels.cuda()

                inducing_points = inducing_points.reshape([inducing_size, LATENT_DIM])
                inducing_labels = inducing_labels.reshape([inducing_size])
                print("Inducing point size : ", inducing_points.size())
                print("Inducing labels size : ", inducing_labels.size())

                latent_gpr = LatentSparseGPR(inducing_points, LATENT_DIM, num_classes).cuda()
                likelihood = gpytorch.likelihoods.SoftmaxLikelihood(num_classes=num_classes, num_features=num_classes, mixing_weights=None).cuda()
             

                gp_start_time = time.time()
                gp_losses, best_gp_accuracy = train_gp(latent_gpr, likelihood, gp_dataloader, gp_test_dataloader, num_data, num_epochs=iteration)
                gp_end_time = time.time()
                print(f"GP Training Time: {gp_end_time - gp_start_time:.2f} seconds")
                # Clear GPU memory
                torch.cuda.empty_cache()

                print(f"Distillation done ! Training downstream model ...")
                latent_gpr.load_state_dict(torch.load("models/infntkcifar_dpp_LL64_gpr.pt"))
                likelihood.load_state_dict(torch.load("models/infntkcifar_dpp_LL64_likelihood.pt"))
                with torch.no_grad():
                    latent_gpr.eval()
                    likelihood.eval()
                    inducing_points_latent = latent_gpr.variational_strategy.base_variational_strategy.inducing_points.view(-1, LATENT_DIM) 
                    inducing_points_latent = inducing_points_latent.view(inducing_size, LATENT_DIM)
                    decoded_inducing_points = inducing_points_latent
                    # decoded_inducing_points = decoder(inducing_points_latent)
                    # decoded_inducing_points = (decoded_inducing_points * 0.5) + 0.5
                    # decoded_inducing_points = torch.clamp(decoded_inducing_points, 0.0, 1.0)
                    # decoded_inducing_points = pca.inverse_transform(inducing_points_latent.cpu().numpy())
                    # decoded_inducing_points = torch.from_numpy(decoded_inducing_points).cuda()
                    # decoded_inducing_points = decoder(inducing_points_latent)
                    # decoded_inducing_points = decoded_inducing_points.unflatten(-1,(3,32,32))
                    decoded_inducing_points = decoded_inducing_points.flatten(start_dim=1)
                    latent_inducing = latent_gpr(inducing_points_latent) #.view(-1, latent_dim))  # [latent_dim * inducing_size]
                    inducing_soft_labels = likelihood(latent_inducing).probs.mean(0)
                # imshow(make_grid(decoded_inducing_points.cpu(), nrow=10))

                nn_losses, best_accuracy_downstream_soft = train_neural_network(DIMS, decoded_inducing_points, inducing_soft_labels, gp_test_dataloader)
                nn_losses, best_accuracy_downstream_hard = train_neural_network_hard(DIMS, decoded_inducing_points, inducing_soft_labels, gp_test_dataloader)


                print(f"Training Size : {num_data}")
                # print(f"Full Training Time : {time_full_stop - time_full_start}")
                # print(f"Full Training Accuracy : {best_accuracy_full}")
                print(f"Best GP Accuracy : {best_gp_accuracy}")
                print(f"Distillation Time : {gp_end_time - gp_start_time}")
                print(f"Best downstream Accuracy(Soft) : {best_accuracy_downstream_soft}")
                print(f"Best downstream Accuracy(Hard) : {best_accuracy_downstream_hard}")
        else:
            print("Downstream training without ELBO maximization ... ")
            for inducing_size in inducing_sizes:
                inducing_points, inducing_labels = per_class_inducing_points(inducing_size, latent_x_list_tensor, labels_list_tensor, num_classes, autoencoder)
                inducing_points = inducing_points.cuda()
                inducing_labels = inducing_labels.cuda()

                inducing_points = inducing_points.reshape([inducing_size, LATENT_DIM])
                inducing_labels = inducing_labels.reshape([inducing_size])
                print("Inducing point size : ", inducing_points.size())
                print("Inducing labels size : ", inducing_labels.size())

                nn_losses, best_accuracy_downstream_hard = train_neural_network_hard_vanilla(DIMS, inducing_points, inducing_labels, gp_test_dataloader)

                print(f"Training Size : {num_data}")
                print(f"Best downstream Accuracy(Hard) : {best_accuracy_downstream_hard}")

if __name__ == "__main__":
    main()
