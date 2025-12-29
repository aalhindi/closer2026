from fastapi import FastAPI, Request, HTTPException, status
from fastapi.responses import PlainTextResponse
from typing import Optional
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
import uvicorn

try:
    comp_stat =  pd.read_csv("flows_summ.csv" ) 
except Exception:
    print("ERROR IN READING FILES")

app = FastAPI()

energy_models = list()
cpu_models = list()
delay_models = list()
delay_prob_models = list()

x_pipe = Pipeline([
    ('poly', PolynomialFeatures(degree=1, include_bias=False )),
    ('scale', StandardScaler())
    ])
x_pipe_2 = Pipeline([
    ('poly', PolynomialFeatures(degree=2, include_bias=False )),
    ('scale', StandardScaler())
    ])

def canonical_key(IPsPorts): # src, sport, dst, dport
    a = (IPsPorts[0], IPsPorts[1])
    b = (IPsPorts[2], IPsPorts[3])
    if a <= b:
        return str(IPsPorts[0]+":"+ IPsPorts[1]+":"+ IPsPorts[2]+":"+  IPsPorts[3])
    else:
        return str(IPsPorts[2]+":"+ IPsPorts[3]+":"+ IPsPorts[0]+":"+ IPsPorts[1])


@app.get("/" , status_code=status.HTTP_200_OK, response_class=PlainTextResponse)
async def handle_get(flow_id:str):
    enrg_reslt = ""
    cpu_reslt = ""
    
    flow_id = canonical_key (flow_id.split(":"))
    stat_row = comp_stat[comp_stat['flow id'] == flow_id ].iloc[:, 6:]
    if len(stat_row) != 1:
        print(flow_id)
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Flow ID not found")
    
    preds = list()
    for frq in range(0, 4):
        enrg_pred =       round( energy_models[frq].predict( x_pipe.transform( stat_row ) )[0] , 6 )
        cpu_pred  =       round( cpu_models[frq].predict( stat_row )[0] , 6 )
        delay_prob_pred = delay_prob_models[frq].predict( stat_row )[0]
        delay_pred =           delay_models[frq].predict( x_pipe_2.transform( stat_row ) )[0]
        
        preds.append ( [ frq, enrg_pred, cpu_pred, delay_prob_pred, delay_pred ] )
        
    preds.sort(key=lambda x: x[1])
    chosen_frq = 0
    
    if preds[chosen_frq][3] == 1:
        for j in range(1,4):
            if preds[j][3] == 0:
                chosen_frq = j
                break
            if j == 3:
                chosen_frq = 3
    
    if chosen_frq < 3 and preds[chosen_frq][4] > 1 :
        for j in range(1,4):
            if preds[chosen_frq][4] < 1 :
                chosen_frq = j
                break
            if j == 3:
                chosen_frq = 3


    
    result = str(chosen_frq) +";"+ str(preds[chosen_frq][2]) +";"+ stat_row['duration'].to_string(index=False)+";"+stat_row['pkt_rate'].to_string(index=False)+";"+ stat_row['pkt num'].to_string(index=False)
    
    return result
    
if __name__ == "__main__":

    for frq in range(0, 4):
        X = comp_stat.iloc[:, 6:]  
        
        #============================================================================================
        y = comp_stat['energy'] 
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        energy_models.append ( Ridge(alpha=1.0, random_state=42) )
        energy_models[frq].fit(x_pipe.fit_transform(X_train), y_train)
        
        #============================================================================================
        y = comp_stat['cpu usg'] 
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        cpu_models.append ( RandomForestRegressor(n_estimators=50, random_state=20 , n_jobs=-1) )
        cpu_models[frq].fit(X_train, y_train)
        
        #============================================================================================
        y = comp_stat['diff time'] 
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        delay_models.append ( Ridge(alpha=1.0, random_state=42) )
        delay_models[frq].fit(x_pipe_2.fit_transform(X_train), y_train)
        
        #============================================================================================
        y = (comp_stat['diff time'] > 1.0).astype(int)
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        delay_prob_models.append( RandomForestClassifier(n_estimators=50) )
        delay_prob_models[frq].fit(X_train, y_train)
        
    uvicorn.run(app, host="0.0.0.0", port=33021)

