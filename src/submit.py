import pandas as pd 


temp = []

for i in range(5):
    temp.append(pd.read_csv(f'results/Submission{i+1}.csv'))
preds = pd.concat([
    temp[0]['Transported'],
    temp[1]['Transported'],
    temp[2]['Transported'],
    temp[3]['Transported'],
    temp[4]['Transported']
], axis=1)


print(preds)
preds = preds.astype(int)
final_vote = (preds.sum(axis=1) >= 3).astype(int)
print(final_vote)
res = pd.DataFrame({"PassengerId": temp[0]['PassengerId'], "Transported": final_vote})
res['Transported'] = res['Transported'].astype(bool)

res.to_csv("Submission6.csv", index=False)

print(res.head())
