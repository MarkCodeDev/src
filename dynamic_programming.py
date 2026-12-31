import numpy as np

def optimizing_plan(N,M,c,h,P,D):
    P=np.array(P[1:N])
    D=np.array(D[1:N])

    cost=c+h
    i=P>cost
    products=np.where(i,np.minimum(D,M),0)
    daily_interest=products*(P-cost)

    return products,np.sum(daily_interest)

N=int(input("Enter number of days: "))
for i in range(1,N):
    P=int(input(f"Enter selling price for day {i}: "))
    D=int(input(f"Enter demand for day {i}: "))
M=int(input("Enter maximum daily capacity: "))
c=int(input("Enter production cost: "))
h=int(input("Enter storage cost: "))

product,sum_interest=optimizing_plan(N,M,c,h,P,D)

print("Daily product quantity: ",product)
print("Total profit: ",sum_interest)
