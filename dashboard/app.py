import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, confusion_matrix,
                             classification_report)
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

st.set_page_config(page_title="RideInsight AI", page_icon="🚕", layout="wide")

st.markdown("""
<style>
.block-container {padding-top: 1.5rem; padding-bottom: 2rem;}
[data-testid="stMetric"] {background:#111827; border:1px solid #263449; padding:16px; border-radius:12px;}
[data-testid="stSidebar"] {background:#0b1220;}
div[data-testid="stMetricValue"] {font-size:1.8rem;}
.small-note {color:#94a3b8;font-size:.85rem;}
</style>
""", unsafe_allow_html=True)

st.title("🚕 RideInsight AI ")
st.caption("Ride cancellation analytics · prediction · booking improvement")
with st.sidebar:
    st.header("Dataset")
    uploaded = st.file_uploader("Upload your Bookings CSV", type=["csv"])
    st.markdown("---")
    st.caption("Expected target column: `Booking_Status`")
    st.caption("Success = completed ride. Other observed statuses = cancelled / unsuccessful.")
    st.markdown("---")
    st.caption("Built from the RideInsight Jupyter workflow")

if uploaded is None:
    st.info("Upload your **Bookings.csv** in the sidebar to activate the dashboard.")
    st.subheader("What this dashboard includes")
    c1,c2,c3 = st.columns(3)
    c1.markdown("### 📊 Operations\nBooking volume, completion and cancellation trends.")
    c2.markdown("### 🤖 ML prediction\nCompare four classifiers and inspect cancellation recall/F1.")
    c3.markdown("### 💡 Improvement\nDiscover risk segments and simulate cancellation reduction.")
    st.stop()

try:
    raw = pd.read_csv(uploaded)
except Exception as e:
    st.error(f"Could not read the CSV: {e}")
    st.stop()

if "Booking_Status" not in raw.columns:
    st.error("This dataset needs a `Booking_Status` column. Please upload the bookings CSV used by the notebook.")
    st.stop()

df = raw.copy()
artifact_cols = [c for c in df.columns if str(c).lower().startswith("unnamed")]
artifact_cols += [c for c in df.columns if c == "Vehicle Images"]
df = df.drop(columns=list(dict.fromkeys(artifact_cols)), errors="ignore")
before = len(df)
df = df.drop_duplicates().copy()
df["Booking_Status"] = df["Booking_Status"].astype("string").str.strip()
df = df[df["Booking_Status"].notna()].copy()
df["Cancelled"] = (df["Booking_Status"].str.lower() != "success").astype(int)
df["Cancellation_Label"] = df["Cancelled"].map({0:"Successful",1:"Cancelled / Unsuccessful"})

if "Date" in df:
    df["_booking_datetime"] = pd.to_datetime(df["Date"], errors="coerce")
else:
    df["_booking_datetime"] = pd.NaT
if "Time" in df:
    t = pd.to_datetime(df["Time"].astype(str), format="%H:%M:%S", errors="coerce")
    hour = t.dt.hour
else:
    hour = pd.Series(np.nan, index=df.index)
df["Booking_Hour"] = df["_booking_datetime"].dt.hour.fillna(hour)
df["Booking_Day"] = df["_booking_datetime"].dt.day
df["Booking_Weekday"] = df["_booking_datetime"].dt.dayofweek
df["Is_Weekend"] = df["Booking_Weekday"].isin([5,6]).astype(float)
df["Peak_Hour"] = df["Booking_Hour"].isin([7,8,9,17,18,19,20]).astype(float)

n = len(df)
cancelled = int(df["Cancelled"].sum())
successful = n-cancelled
rate = cancelled/n if n else 0
tab_overview, tab_patterns, tab_model, tab_segments, tab_actions = st.tabs(
    ["📊 Overview", "🔎 Cancellation patterns", "🤖 ML model", "🧩 Booking segments", "💡 Action simulator"])

with tab_overview:
    st.subheader("Operations overview")
    st.caption(f"{n:,} valid bookings · {before-len(df):,} duplicate rows removed · {len(raw.columns)} source columns")
    a,b,c,d = st.columns(4)
    a.metric("Total bookings", f"{n:,}")
    b.metric("Successful rides", f"{successful:,}", f"{successful/n*100:.1f}%" if n else "—")
    c.metric("Cancelled / unsuccessful", f"{cancelled:,}", f"{rate*100:.1f}% of bookings")
    d.metric("Completion rate", f"{(1-rate)*100:.1f}%")
    left,right = st.columns([1,1])
    with left:
        status = df["Booking_Status"].value_counts().rename_axis("Status").reset_index(name="Bookings")
        st.plotly_chart(px.pie(status, names="Status", values="Bookings", hole=.58,
                              title="Booking status mix", color_discrete_sequence=px.colors.qualitative.Set2),
                        use_container_width=True)
    with right:
        label = df["Cancellation_Label"].value_counts().rename_axis("Outcome").reset_index(name="Bookings")
        st.plotly_chart(px.bar(label, x="Outcome", y="Bookings", color="Outcome",
                              title="Successful vs unsuccessful rides",
                              color_discrete_sequence=["#16a34a","#f97316"]),
                        use_container_width=True)
    if df["_booking_datetime"].notna().any():
        daily = df.dropna(subset=["_booking_datetime"]).assign(DateOnly=lambda x:x["_booking_datetime"].dt.date).groupby("DateOnly").agg(Bookings=("Cancelled","size"),Cancelled=("Cancelled","sum")).reset_index()
        daily["Cancellation rate"] = daily["Cancelled"]/daily["Bookings"]*100
        st.plotly_chart(px.line(daily, x="DateOnly", y="Bookings", title="Daily booking volume", markers=True),
                        use_container_width=True)
    with st.expander("Dataset preview and quality"):
        st.dataframe(df.drop(columns=["_booking_datetime"], errors="ignore").head(30), use_container_width=True)
        quality = pd.DataFrame({"Column":raw.columns, "Missing":raw.isna().sum().values,
                                "Missing %":(raw.isna().mean()*100).round(2).values,
                                "Unique":raw.nunique(dropna=True).values,
                                "Type":raw.dtypes.astype(str).values})
        st.dataframe(quality, use_container_width=True)

with tab_patterns:
    st.subheader("Where and when are rides being lost?")
    col1,col2 = st.columns(2)
    with col1:
        if "Vehicle_Type" in df:
            v = df.groupby("Vehicle_Type", dropna=False).agg(Bookings=("Cancelled","size"),Cancelled=("Cancelled","sum")).reset_index()
            v["Cancellation rate (%)"] = v.Cancelled/v.Bookings*100
            st.plotly_chart(px.bar(v.sort_values("Cancellation rate (%)",ascending=False),
                                   x="Vehicle_Type",y="Cancellation rate (%)",hover_data=["Bookings","Cancelled"],
                                   title="Cancellation rate by vehicle type", color="Cancellation rate (%)",
                                   color_continuous_scale="Oranges"), use_container_width=True)
        else: st.info("Vehicle_Type column not available.")
    with col2:
        h = df.dropna(subset=["Booking_Hour"]).groupby("Booking_Hour").agg(Bookings=("Cancelled","size"),Cancelled=("Cancelled","sum")).reset_index()
        if len(h):
            h["Cancellation rate (%)"] = h.Cancelled/h.Bookings*100
            st.plotly_chart(px.line(h,x="Booking_Hour",y="Cancellation rate (%)",markers=True,
                                   hover_data=["Bookings","Cancelled"],title="Cancellation rate by booking hour"),
                            use_container_width=True)
        else: st.info("No usable booking time information.")
    col3,col4 = st.columns(2)
    with col3:
        if "Pickup_Location" in df:
            p = df.groupby("Pickup_Location",dropna=False).agg(Bookings=("Cancelled","size"),Cancelled=("Cancelled","sum")).reset_index()
            p = p[p.Bookings>=min(100, max(1, int(p.Bookings.max())))]
            p["Cancellation rate (%)"] = p.Cancelled/p.Bookings*100
            st.plotly_chart(px.bar(p.nlargest(15,"Cancellation rate (%)"),x="Cancellation rate (%)",y="Pickup_Location",
                                   orientation="h",title="Highest cancellation pickup areas (volume filtered)",
                                   hover_data=["Bookings","Cancelled"]),use_container_width=True)
        else: st.info("Pickup_Location column not available.")
    with col4:
        reason_cols=[c for c in ["Canceled_Rides_by_Driver","Canceled_Rides_by_Customer","Incomplete_Rides_Reason"] if c in df]
        if reason_cols:
            chunks=[]
            for c in reason_cols:
                z=df[c].dropna().astype(str).value_counts().head(10).rename_axis("Reason").reset_index(name="Count")
                z["Source"]=c
                chunks.append(z)
            reasons=pd.concat(chunks,ignore_index=True)
            st.plotly_chart(px.bar(reasons,x="Count",y="Reason",color="Source",orientation="h",
                                   title="Recorded cancellation / incomplete reasons"),use_container_width=True)
        else: st.info("No cancellation reason fields available.")

with tab_model:
    st.subheader("Cancellation prediction model comparison")
    candidate = ["Vehicle_Type","Pickup_Location","Drop_Location","Booking_Value","Payment_Method",
                 "Booking_Hour","Booking_Day","Booking_Weekday","Is_Weekend","Peak_Hour"]
    features=[c for c in candidate if c in df.columns]
    if len(features)==0 or df["Cancelled"].nunique()<2 or n<30:
        st.warning("Not enough usable data to train the model. Need at least 30 rows, both outcome classes, and one supported booking-time feature.")
    else:
        st.caption("Only booking-time fields are used. Post-outcome fields (ratings, cancellation reasons and turnaround times) are excluded to reduce leakage.")
        st.write("**Model features:** " + ", ".join(features))
        if st.button("Train / refresh models", type="primary"):
            X=df[features].copy()
            y=df["Cancelled"].astype(int)
            nums=X.select_dtypes(include=np.number).columns.tolist()
            cats=[c for c in X.columns if c not in nums]
            valid=df["_booking_datetime"].notna()
            if valid.sum()>=int(.6*n):
                order=df.loc[valid].sort_values("_booking_datetime").index
                cut=int(.8*len(order))
                train_idx=order[:cut].union(df.index[~valid])
                test_idx=order[cut:]
                split="Chronological 80/20"
            else:
                train_idx,test_idx=train_test_split(df.index,test_size=.2,random_state=42,stratify=y)
                split="Stratified random 80/20"
            if len(test_idx)==0 or y.loc[train_idx].nunique()<2:
                st.error("The data split does not contain enough examples of both classes to evaluate reliably.")
            else:
                num_pipe=Pipeline([("imputer",SimpleImputer(strategy="median")),("scale",StandardScaler())])
                cat_pipe=Pipeline([("imputer",SimpleImputer(strategy="most_frequent")),("onehot",OneHotEncoder(handle_unknown="ignore"))])
                prep=ColumnTransformer([("num",num_pipe,nums),("cat",cat_pipe,cats)])
                models={
                    "Logistic Regression":LogisticRegression(max_iter=1500,class_weight="balanced",random_state=42),
                    "Decision Tree":DecisionTreeClassifier(max_depth=12,min_samples_leaf=10,class_weight="balanced",random_state=42),
                    "Random Forest":RandomForestClassifier(n_estimators=180,min_samples_leaf=3,class_weight="balanced_subsample",n_jobs=-1,random_state=42),
                    "Gradient Boosting":GradientBoostingClassifier(n_estimators=120,learning_rate=.05,max_depth=3,random_state=42)
                }
                rows=[]; fitted={}
                Xtr,Xte=X.loc[train_idx],X.loc[test_idx]
                ytr,yte=y.loc[train_idx],y.loc[test_idx]
                for name,est in models.items():
                    pipe=Pipeline([("prep",prep),("model",est)])
                    pipe.fit(Xtr,ytr)
                    pred=pipe.predict(Xte); prob=pipe.predict_proba(Xte)[:,1]
                    auc=roc_auc_score(yte,prob) if yte.nunique()==2 else np.nan
                    rows.append({"Model":name,"Accuracy":accuracy_score(yte,pred),
                                 "Precision (Cancellation)":precision_score(yte,pred,zero_division=0),
                                 "Recall (Cancellation)":recall_score(yte,pred,zero_division=0),
                                 "F1 (Cancellation)":f1_score(yte,pred,zero_division=0),"ROC-AUC":auc})
                    fitted[name]=(pipe,pred,prob)
                result=pd.DataFrame(rows).sort_values(["F1 (Cancellation)","ROC-AUC"],ascending=False)
                best=result.iloc[0]["Model"]
                st.session_state["model_results"]=result
                st.session_state["model_fitted"]=fitted
                st.session_state["model_best"]=best
                st.session_state["model_ytest"]=yte
                st.session_state["model_split"]=split
        if "model_results" in st.session_state:
            result=st.session_state["model_results"]
            best=st.session_state["model_best"]
            st.success(f"Best model: {best} · selected by cancellation F1, then ROC-AUC")
            st.caption(f"Evaluation split: {st.session_state['model_split']}")
            st.dataframe(result.style.format({c:"{:.3f}" for c in result.columns if c!="Model"}),use_container_width=True)
            plot=result.melt(id_vars="Model",var_name="Metric",value_name="Score")
            st.plotly_chart(px.bar(plot,x="Model",y="Score",color="Metric",barmode="group",
                                   title="Model performance comparison",range_y=[0,1]),use_container_width=True)
            pipe,pred,prob=st.session_state["model_fitted"][best]
            yt=st.session_state["model_ytest"]
            cm=confusion_matrix(yt,pred,labels=[0,1])
            fig=px.imshow(cm,text_auto=True,x=["Predicted success","Predicted cancelled"],
                          y=["Actual success","Actual cancelled"],color_continuous_scale="Blues",
                          title=f"Confusion matrix · {best}")
            st.plotly_chart(fig,use_container_width=True)
            if hasattr(pipe.named_steps["model"],"feature_importances_"):
                names=pipe.named_steps["prep"].get_feature_names_out()
                vals=pipe.named_steps["model"].feature_importances_
                imp=pd.DataFrame({"Feature":names,"Importance":vals}).nlargest(15,"Importance")
                st.plotly_chart(px.bar(imp.sort_values("Importance"),x="Importance",y="Feature",
                                       orientation="h",title="Top feature importance"),use_container_width=True)
            st.download_button("Download model comparison CSV",result.to_csv(index=False).encode(),
                               "RideInsight_Model_Comparison.csv","text/csv")
        else:
            st.info("Click **Train / refresh models** to run all four classifiers. Training can take a little time on large datasets.")

with tab_segments:
    st.subheader("K-Means booking pattern discovery")
    segment_features=[c for c in ["Vehicle_Type","Pickup_Location","Drop_Location","Booking_Value",
                                  "Payment_Method","Booking_Hour","Booking_Day","Booking_Weekday","Is_Weekend","Peak_Hour"] if c in df]
    if len(segment_features)==0 or n<20:
        st.info("Not enough booking-time fields or rows to create segments.")
    else:
        max_sample=min(12000,n)
        sample_size=st.slider("Bookings used for clustering",min_value=min(20,max_sample),max_value=max_sample,
                              value=min(3000,max_sample),step=max(1,min(500,max_sample//20)))
        k=st.slider("Number of clusters",2,8,4)
        if st.button("Discover booking segments"):
            sample=df.sample(sample_size,random_state=42)
            Xc=sample[segment_features]
            nums=Xc.select_dtypes(include=np.number).columns.tolist()
            cats=[c for c in Xc if c not in nums]
            cp=ColumnTransformer([
                ("num",Pipeline([("imp",SimpleImputer(strategy="median")),("scale",StandardScaler())]),nums),
                ("cat",Pipeline([("imp",SimpleImputer(strategy="most_frequent")),("oh",OneHotEncoder(handle_unknown="ignore"))]),cats)
            ])
            matrix=cp.fit_transform(Xc)
            km=KMeans(n_clusters=k,random_state=42,n_init=10)
            labels=km.fit_predict(matrix)
            out=pd.DataFrame({"Cluster":labels,"Cancelled":sample["Cancelled"].values})
            summary=out.groupby("Cluster").agg(Bookings=("Cancelled","size"),Cancellations=("Cancelled","sum"),
                                                Cancellation_Rate=("Cancelled","mean")).reset_index()
            summary["Cancellation rate (%)"]=summary.Cancellation_Rate*100
            st.session_state["cluster_summary"]=summary
            st.session_state["cluster_sil"]=silhouette_score(matrix,labels,sample_size=min(2000,len(labels)),random_state=42) if len(np.unique(labels))>1 else np.nan
        if "cluster_summary" in st.session_state:
            summary=st.session_state["cluster_summary"]
            st.metric("Silhouette score",f"{st.session_state['cluster_sil']:.3f}")
            st.dataframe(summary.drop(columns=["Cancellation_Rate"]),use_container_width=True)
            st.plotly_chart(px.bar(summary,x="Cluster",y="Cancellation rate (%)",color="Cancellation rate (%)",
                                   title="Cancellation rate by booking segment",color_continuous_scale="Oranges"),
                            use_container_width=True)
            st.download_button("Download segment summary",summary.to_csv(index=False).encode(),
                               "RideInsight_Cluster_Summary.csv","text/csv")

with tab_actions:
    st.subheader("What-if cancellation reduction simulator")
    st.caption("Scenario estimate only — it is not a causal prediction or guarantee.")
    x,y,z=st.columns(3)
    x.metric("Baseline bookings",f"{n:,}")
    y.metric("Baseline cancellations",f"{cancelled:,}")
    z.metric("Baseline cancellation rate",f"{rate*100:.2f}%")
    reduction=st.slider("Hypothetical cancellation-rate reduction",0,80,15,step=5)
    new_rate=rate*(1-reduction/100)
    new_cancel=round(n*new_rate)
    extra=cancelled-new_cancel
    a,b,c=st.columns(3)
    a.metric("Estimated new cancellation rate",f"{new_rate*100:.2f}%")
    b.metric("Estimated cancellations",f"{new_cancel:,}",f"{-extra:,} vs baseline")
    c.metric("Potential additional successful rides",f"{extra:,}")
    st.progress(int(reduction))
    st.markdown("### Suggested operational checks")
    suggestions=[]
    if "Vehicle_Type" in df:
        v=df.groupby("Vehicle_Type").agg(Bookings=("Cancelled","size"),Cancelled=("Cancelled","sum"))
        v=v[v.Bookings>=100]
        if len(v):
            v["rate"]=v.Cancelled/v.Bookings
            worst=v.rate.idxmax()
            suggestions.append(f"Review vehicle segment **{worst}** ({v.loc[worst,'rate']*100:.1f}% cancellation rate across {int(v.loc[worst,'Bookings']):,} bookings).")
    if "Pickup_Location" in df:
        p=df.groupby("Pickup_Location").agg(Bookings=("Cancelled","size"),Cancelled=("Cancelled","sum"))
        p=p[p.Bookings>=100]
        if len(p):
            p["rate"]=p.Cancelled/p.Bookings
            worst=p.rate.idxmax()
            suggestions.append(f"Investigate pickup area **{worst}** ({p.loc[worst,'rate']*100:.1f}% cancellation rate).")
    h=df.dropna(subset=["Booking_Hour"]).groupby("Booking_Hour").agg(Bookings=("Cancelled","size"),Cancelled=("Cancelled","sum"))
    if len(h):
        h["rate"]=h.Cancelled/h.Bookings
        peak=int(h.rate.idxmax())
        suggestions.append(f"Review driver availability around **{peak:02d}:00** (highest observed hourly cancellation rate).")
    suggestions += ["Improve dispatch coverage in high-risk time/location segments.",
                    "Send timely booking confirmations and reminders.",
                    "Test targeted incentives and measure outcomes before scaling.",
                    "Track completion rate, cancellation rate and customer experience weekly."]
    for i,s in enumerate(suggestions,1):
        st.markdown(f"{i}. {s}")

st.markdown("---")
st.markdown('<p class="small-note">RideInsight AI · Analysis is descriptive. Observed associations do not establish causation. Model quality should be assessed using cancellation-class recall, F1 and ROC-AUC—not accuracy alone.</p>',unsafe_allow_html=True)
