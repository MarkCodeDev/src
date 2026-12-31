import numpy as np

def optimizing_plan(N,M,c,h,P,D):
    P=np.array(P[1:N])
    D=np.array(D[1:N])

    cost=c+h
    i=P>cost
    products=np.where(i,np.minimum(D,M),0)
    daily_interest=products*(P-cost)

    return products,np.sum(daily_interest)

N=int(input("Nhap so ngay: "))
for i in range(1,N):
    P=int(input(f"Nhap gia ban ngay {i}: "))
    D=int(input(f"Nhap nhu cau ngay {i}: "))
M=int(input("Cong suat toi da moi ngay: "))
c=int(input("Chi phi san xuat: "))
h=int(input("Phi luu kho: "))

product,sum_interest=optimizing_plan(N,M,c,h,P,D)

print("Luong san xuat tung ngay: ",product)
print("Tong loi nhuan: ",sum_interest)