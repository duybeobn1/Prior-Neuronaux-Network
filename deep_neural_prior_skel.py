import numpy as np
import torch
from torch import nn
from torch import optim
import torch.nn.functional as F
from PIL import Image 
import torchvision.transforms as transforms 
from matplotlib import pyplot as plt


class MyUNet(nn.Module):
    def __init__(self):
        super(MyUNet, self).__init__()

        # Encoding layers
        self.down1 = nn.Conv2d(16, 32, kernel_size = 5, stride = 2, padding = 2 )
        self.down2 = nn.Conv2d(32, 64, kernel_size = 5, stride = 2, padding = 2 ) 
        self.down3 = nn.Conv2d(64, 128, kernel_size = 5, stride = 2, padding = 2 ) 
        self.down4 = nn.Conv2d(128, 256, kernel_size = 5, stride = 2, padding = 2 )

        # Skip convolutions 
        self.skip1 = nn.Conv2d(128, 128, kernel_size = 5, padding = 2)
        self.skip2 = nn.Conv2d(64, 64, kernel_size = 5, padding = 2)

        # (64, 4, 5, 1, 2) 
        # (128, 4, 5, 1, 2)
        # Decoding layers
        self.up4 = nn.ConvTranspose2d(256, 128, 4, stride = 2, padding = 1)
        self.up3 = nn.ConvTranspose2d(128 + 128, 64, 4, stride = 2, padding = 1) # concatenate skip connection
        self.up2 = nn.ConvTranspose2d(64 + 64, 32, 4, stride = 2, padding = 1)   # concatenate skip connection
        self.up1 = nn.ConvTranspose2d(32, 3, 4, stride = 2, padding = 1)


    def forward(self,x):

        # Encoder 
        d1 = F.leaky_relu(self.down1(x))
        d2 = F.leaky_relu(self.down2(d1))
        d3 = F.leaky_relu(self.down3(d2))
        d4 = F.leaky_relu(self.down4(d3))


        # output = input + 2 * padding - kernel_size + 1
        # Skips
        skip_d3 = self.skip1(d3) # skip connection after d3
        skip_d2 = self.skip2(d2) # skip connection after d2

        # Decoder 
        u4 = F.leaky_relu(self.up4(d4))
        u3 = F.leaky_relu(self.up3(torch.cat([u4, skip_d3], dim = 1))) # concatenate skip connection, dim = 1 channel dim, dim = 0 batch dim
        u2 = F.leaky_relu(self.up2(torch.cat([u3, skip_d2], dim = 1))) # concatenate skip connection
        x = torch.sigmoid(self.up1(u2)) # sigmoid with the last layer in (0,1) range

        return x
    

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

myunet = MyUNet()
myunet.to(device)


input_img = Image.open('testcrop.jpg')
transform = transforms.Compose([transforms.PILToTensor()])
target = transform(input_img)/255
target = target.unsqueeze(0).float().to(device)

h = target.size()[2] 
w = target.size()[3]
z = torch.rand(1,16, h, w).to(device)


#Loss and optimizer
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(myunet.parameters(), lr=1e-3)
losslog = []

#test
for i in range(0,2000):
    optimizer.zero_grad() # gradient reset
    output = myunet(z) # forward pass
    loss = criterion(output, target) # compute loss
    loss.backward() # backpropagation
    optimizer.step() # update weights
    losslog.append(loss.item()) # log the loss 
    
output = myunet(z)

plt.imsave('final.jpg', output[0].cpu().detach().permute(1,2,0).numpy())

# display the loss
plt.figure(figsize=(6,4))
plt.yscale('log')
plt.plot(losslog, label = 'loss ({:.4f})'.format(losslog[-1]))
plt.xlabel("Epochs")
plt.legend()
plt.show()
plt.close()
