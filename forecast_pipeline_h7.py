"""Reusable preprocessing and batch inference for direct 7-day demand forecasting."""
from pathlib import Path
import io
import zipfile
import numpy as np
import pandas as pd

REQUIRED = ["Product_Code", "Warehouse", "Product_Category", "Date", "Order_Demand"]
KEYS = ["Product_Code", "Warehouse", "Product_Category"]
HORIZON = 7
MIN_HISTORY = 56
ACTIVE_WINDOW = 90
ORIGIN_WEEKDAY = 6  # Sunday, after the day has ended.
LAGS = (0, 1, 7, 14, 28, 56)
ROLLS = (7, 14, 28, 56)
CATEGORICAL = ["Warehouse", "Product_Category"]
NUMERIC = ([f"lag_{i}" for i in LAGS] +
           [f"mean_{i}" for i in ROLLS] +
           ["std_7", "std_28", "positive_days_28", "days_since_positive",
            "age_days", "month_sin", "month_cos", "week_sin", "week_cos"])
BASE_NUMERIC = NUMERIC.copy()
BASE_FEATURES = CATEGORICAL + BASE_NUMERIC
EXTRA_NUMERIC = [
    "mean_84", "mean_182", "mean_364", "std_84", "std_182",
    "rate_positive_84", "rate_positive_182", "avg_positive_84",
    "last_positive_qty", "hist_mean", "hist_positive_rate",
    "weekly_lag_7", "weekly_lag_28", "weekly_lag_364", "has_annual_lag",
    "ewm_28", "ewm_84", "tsb_occurrence", "tsb_size", "tsb_7",
    "ratio_mean28_182", "ratio_mean7_84", "product_mean28", "product_mean84",
    "product_share28"
]
PRIOR_NUMERIC = BASE_NUMERIC + EXTRA_NUMERIC
PRIOR_FEATURES = CATEGORICAL + PRIOR_NUMERIC
TARGET_EXTRA = [
    "week_sum_lag14","week_sum_lag21","week_sum_lag42","week_sum_lag84","week_sum_lag182",
    "annual_window28_mean","weekly_std13","weekly_std26",
    "weekly_median13","weekly_max13","weekly_positive_rate13","weekly_positive_avg13",
    "weekly_q75_13","weekly_ewm13","weekly_perm_cv13","product_mean7","product_mean182",
    "product_trend7_84","product_share84","category_wh_trend28_182","category_wh_mean28",
    "historical_week_volatility"
]
NUMERIC = PRIOR_NUMERIC + TARGET_EXTRA
FEATURES = CATEGORICAL + NUMERIC
# Predefined reduced features; audit on validation (not selected by holdout).
REDUCED_FEATURES = BASE_FEATURES + [
    "mean_84", "mean_182", "mean_364", "rate_positive_84", "avg_positive_84",
    "hist_mean", "weekly_lag_364", "has_annual_lag", "ewm_84", "tsb_7",
    "ratio_mean28_182", "product_mean84", "product_share28"
]

def read_dataset(source):
    """Read CSV or ZIP containing exactly one CSV; source may be Path or bytes."""
    obj = io.BytesIO(source) if isinstance(source, bytes) else source
    if zipfile.is_zipfile(obj):
        if hasattr(obj, "seek"):
            obj.seek(0)
        with zipfile.ZipFile(obj) as z:
            names = [n for n in z.namelist() if n.lower().endswith(".csv") and not n.startswith("__MACOSX/")]
            if len(names) != 1:
                raise ValueError("ZIP harus berisi tepat satu file CSV.")
            with z.open(names[0]) as f:
                df = pd.read_csv(f)
    else:
        if hasattr(obj, "seek"):
            obj.seek(0)
        df = pd.read_csv(obj)
    df.columns = df.columns.str.strip()
    missing = set(REQUIRED) - set(df.columns)
    if missing:
        raise ValueError(f"Kolom wajib tidak ada: {sorted(missing)}")
    return df[REQUIRED].copy()

def parse_dataset(raw):
    """Parse fields and audit; negative values are excluded from gross demand."""
    work = raw.copy()
    for col in KEYS:
        work[col] = work[col].astype("string").str.strip().replace("", pd.NA)
    date = pd.to_datetime(work["Date"], format="mixed", errors="coerce").dt.normalize()
    text = work["Order_Demand"].astype("string").str.strip()
    value = pd.to_numeric(text.str.replace(r"^\((\d+(?:\.\d+)?)\)$", r"-\1", regex=True),
                          errors="coerce").replace([np.inf, -np.inf], np.nan)
    invalid = date.isna() | value.isna() | work[KEYS].isna().any(axis=1)
    audit = {
        "raw_rows": len(raw), "missing_date": int(raw["Date"].isna().sum()),
        "invalid_or_missing_date": int(date.isna().sum()),
        "invalid_or_missing_demand": int(value.isna().sum()),
        "duplicate_exact_rows": int(raw.duplicated().sum()),
        "negative_rows": int(value.lt(0).sum()), "zero_rows": int(value.eq(0).sum()),
        "invalid_rows_removed": int(invalid.sum())
    }
    work["Date"] = date
    work["Signed_Demand"] = value
    work = work.loc[~invalid, KEYS + ["Date", "Signed_Demand"]].copy()
    if work.empty:
        raise ValueError("Tidak ada baris valid setelah pembersihan.")
    # No transaction identifier: do not assume identical rows are duplicates.
    # Negative values are not positive requests; retain for separate audit.
    work["Demand"] = work["Signed_Demand"].clip(lower=0).astype("float64")
    audit["valid_rows"] = len(work)
    conflict = work.groupby("Product_Code", observed=True)["Product_Category"].nunique()
    if (conflict > 1).any():
        raise ValueError("Satu Product_Code memiliki lebih dari satu Product_Category; perlu verifikasi.")
    return work, audit

def aggregate_daily(clean):
    return (clean.groupby(KEYS + ["Date"], observed=True, as_index=False)["Demand"]
            .sum().sort_values(KEYS + ["Date"]).reset_index(drop=True))

def weekly_origin_dates(start, end):
    return pd.date_range(start, end, freq="W-SUN")

def make_features(daily, origins, end_date, with_target=True):
    """Features as of day t (inclusive); outcome sum t+1 through t+7.
    Assumes no row on a calendar day = zero recorded demand for an observed pair.
    Pair eligibility: >=56 days history and positive demand in trailing 90 days.
    """
    end_date = pd.Timestamp(end_date).normalize()
    origins = pd.DatetimeIndex(origins).normalize().unique().sort_values()
    if len(origins) == 0 or (origins.dayofweek != ORIGIN_WEEKDAY).any():
        raise ValueError("Tanggal origin harus hari Minggu.")
    if origins.max() > end_date:
        raise ValueError("Origin tidak boleh setelah tanggal akhir data yang dinyatakan lengkap.")
    if with_target:
        origins = origins[origins + pd.Timedelta(days=HORIZON) <= end_date]
    parts = []
    # Product-level history pooled across warehouses; only values through each origin are read.
    daily = daily[daily["Date"] <= end_date]
    if daily.empty:
        raise ValueError("Tidak ada data sampai origin.")
    global_first = pd.Timestamp(daily.Date.min()).normalize()
    global_n = (end_date - global_first).days + 1
    pooled = {}
    pg = daily.groupby(["Product_Code","Date"],observed=True,as_index=False)["Demand"].sum()
    for sku, group in pg.groupby("Product_Code",observed=True,sort=False):
        vec=np.zeros(global_n,dtype=np.float64)
        offsets=(group.Date-global_first).dt.days.to_numpy()
        vec[offsets]=group.Demand.to_numpy(dtype=np.float64)
        pooled[sku]=np.r_[0.,np.cumsum(vec)]
    catpool={}
    cg=daily.groupby(["Warehouse","Product_Category","Date"],observed=True,as_index=False)["Demand"].sum()
    for group_key,group in cg.groupby(["Warehouse","Product_Category"],observed=True,sort=False):
        vec=np.zeros(global_n,dtype=np.float64)
        offsets=(group.Date-global_first).dt.days.to_numpy()
        vec[offsets]=group.Demand.to_numpy(dtype=np.float64)
        catpool[group_key]=np.r_[0.,np.cumsum(vec)]
    for key, g in daily.groupby(KEYS, observed=True, sort=False):
        g = g[g["Date"] <= end_date]
        if g.empty:
            continue
        first = pd.Timestamp(g["Date"].min()).normalize()
        valid = origins[origins >= first + pd.Timedelta(days=MIN_HISTORY)]
        if len(valid) == 0:
            continue
        # Series begins at first observation (not at arbitrary global panel start).
        n = (end_date - first).days + 1
        arr = np.zeros(n, dtype=np.float64)
        observed = (g["Date"] - first).dt.days.to_numpy()
        arr[observed] = g["Demand"].to_numpy(dtype=np.float64)
        ix = (valid - first).days.to_numpy()
        pos = (arr > 0).astype(np.int32)
        counts = np.r_[0, np.cumsum(pos)]
        recent = counts[ix + 1] - counts[np.maximum(ix + 1 - ACTIVE_WINDOW, 0)]
        ix = ix[recent > 0]
        if not len(ix):
            continue
        date = first + pd.to_timedelta(ix, unit="D")
        cumulative = np.r_[0.0, np.cumsum(arr)]
        square_c = np.r_[0.0, np.cumsum(arr ** 2)]
        output = {"Product_Code": key[0], "Warehouse": key[1], "Product_Category": key[2],
                  "Origin": date, "Target_Start": date + pd.Timedelta(days=1),
                  "Target_End": date + pd.Timedelta(days=HORIZON)}
        for lag in LAGS:
            output[f"lag_{lag}"] = arr[ix - lag]
        for window in ROLLS:
            output[f"mean_{window}"] = (cumulative[ix+1] - cumulative[ix+1-window]) / window
        for window in (7, 28):
            avg = output[f"mean_{window}"]
            sq = (square_c[ix+1] - square_c[ix+1-window]) / window
            output[f"std_{window}"] = np.sqrt(np.maximum(sq - avg**2, 0))
        last_pos = np.maximum.accumulate(np.where(pos > 0, np.arange(n), -1))
        output["positive_days_28"] = counts[ix+1] - counts[ix+1-28]
        output["days_since_positive"] = ix - last_pos[ix]
        output["age_days"] = ix
        output["month_sin"] = np.sin(2*np.pi*(date.month.to_numpy()-1)/12)
        output["month_cos"] = np.cos(2*np.pi*(date.month.to_numpy()-1)/12)
        week = date.isocalendar().week.to_numpy(dtype=float)
        output["week_sin"] = np.sin(2*np.pi*(week-1)/52.18)
        output["week_cos"] = np.cos(2*np.pi*(week-1)/52.18)
        # Long-window statistics use available history only; no artificial pre-launch zeros.
        for window in (84,182,364):
            left=np.maximum(ix+1-window,0); length=ix+1-left
            total=cumulative[ix+1]-cumulative[left]
            avg=total/length
            output[f"mean_{window}"]=avg
            if window in (84,182):
                sq=(square_c[ix+1]-square_c[left])/length
                output[f"std_{window}"]=np.sqrt(np.maximum(sq-avg**2,0))
                numpos=counts[ix+1]-counts[left]
                output[f"rate_positive_{window}"]=numpos/length
                if window==84:
                    output["avg_positive_84"]=np.divide(total,numpos,out=np.zeros_like(total),where=numpos>0)
        output["last_positive_qty"]=arr[np.maximum(last_pos[ix],0)]
        output["hist_mean"]=cumulative[ix+1]/(ix+1)
        output["hist_positive_rate"]=counts[ix+1]/(ix+1)
        for offset in (7,28,364):
            right=ix+1-offset;left=right-7
            ok=left>=0
            values=(cumulative[np.maximum(right,0)]-cumulative[np.maximum(left,0)])
            output[f"weekly_lag_{offset}"]=np.where(ok,values,7*output["hist_mean"])
        output["has_annual_lag"]=(ix+1-364-7>=0).astype(float)
        for span in (28,84):
            output[f"ewm_{span}"]=pd.Series(arr).ewm(span=span,adjust=False).mean().to_numpy()[ix]
        # TSB-style occurrence probability and nonzero demand-size smoothing.
        occ=pd.Series(pos).ewm(alpha=.10,adjust=False).mean().to_numpy()
        size=pd.Series(np.where(pos>0,arr,np.nan)).ewm(alpha=.10,adjust=False,ignore_na=True).mean().fillna(0).to_numpy()
        output["tsb_occurrence"]=occ[ix];output["tsb_size"]=size[ix]
        output["tsb_7"]=7*occ[ix]*size[ix]
        output["ratio_mean28_182"]=np.log1p(output["mean_28"])-np.log1p(output["mean_182"])
        output["ratio_mean7_84"]=np.log1p(output["mean_7"])-np.log1p(output["mean_84"])
        pc=pooled[key[0]]
        pi=(date-global_first).days.to_numpy()
        for window in (28,84):
            left=np.maximum(pi+1-window,0)
            output[f"product_mean{window}"]=(pc[pi+1]-pc[left])/(pi+1-left)
        output["product_share28"]=np.divide(output["mean_28"],output["product_mean28"],out=np.zeros(len(ix)),where=output["product_mean28"]>0)
        # Previous complete weeks measured as totals, including the most recent ended week.
        # Historical day-level sums are evaluated as of origin only.
        for offset in (14,21,42,84,182):
            right=ix+1-offset;left=right-7
            ok=left>=0
            val=cumulative[np.maximum(right,0)]-cumulative[np.maximum(left,0)]
            output[f"week_sum_lag{offset}"]=np.where(ok,val,7*output["hist_mean"])
        # Same seasonal interval around one year ago (+/- 14 days, still 350+ days historical).
        right=ix+1-350;left=right-28
        avail=left>=0
        output["annual_window28_mean"]=np.where(avail,(cumulative[np.maximum(right,0)]-cumulative[np.maximum(left,0)])/28,output["hist_mean"])
        # Align weekly buckets to Sundays. Weekly origin eligibility preserved.
        start_sunday=(6-first.dayofweek)%7
        sundays=np.arange(start_sunday,n,7)
        week_right=sundays+1; week_left=np.maximum(week_right-7,0)
        week_values=cumulative[week_right]-cumulative[week_left]
        weekly_series=pd.Series(week_values)
        wi=(ix-start_sunday)//7
        w13=weekly_series.rolling(13,min_periods=1)
        w26=weekly_series.rolling(26,min_periods=1)
        output["weekly_std13"]=w13.std(ddof=0).to_numpy()[wi]
        output["weekly_std26"]=w26.std(ddof=0).to_numpy()[wi]
        output["weekly_median13"]=w13.median().to_numpy()[wi]
        output["weekly_max13"]=w13.max().to_numpy()[wi]
        output["weekly_q75_13"]=w13.quantile(.75).to_numpy()[wi]
        wpos=(weekly_series>0).astype(float)
        wfreq=wpos.rolling(13,min_periods=1).mean()
        output["weekly_positive_rate13"]=wfreq.to_numpy()[wi]
        wmean=w13.mean().to_numpy()[wi]
        output["weekly_positive_avg13"]=np.divide(wmean,output["weekly_positive_rate13"],out=np.zeros_like(wmean),where=output["weekly_positive_rate13"]>0)
        output["weekly_ewm13"]=weekly_series.ewm(span=13,adjust=False).mean().to_numpy()[wi]
        output["weekly_perm_cv13"]=np.divide(output["weekly_std13"],1+wmean)
        output["historical_week_volatility"]=weekly_series.expanding(min_periods=1).std(ddof=0).to_numpy()[wi]
        # Additional pooled origin features, not based on future values.
        for window in (7,182):
            left=np.maximum(pi+1-window,0)
            output[f"product_mean{window}"]=(pc[pi+1]-pc[left])/(pi+1-left)
        output["product_trend7_84"]=np.log1p(output["product_mean7"])-np.log1p(output["product_mean84"])
        output["product_share84"]=np.divide(output["mean_84"],output["product_mean84"],out=np.zeros(len(ix)),where=output["product_mean84"]>0)
        cc=catpool[(key[1],key[2])]
        l28=np.maximum(pi+1-28,0);l182=np.maximum(pi+1-182,0)
        c28=(cc[pi+1]-cc[l28])/(pi+1-l28)
        c182=(cc[pi+1]-cc[l182])/(pi+1-l182)
        output["category_wh_mean28"]=c28
        output["category_wh_trend28_182"]=np.log1p(c28)-np.log1p(c182)
        output["baseline_tsb"]=output["tsb_7"]
        output["baseline_seasonal"] = output["mean_7"] * HORIZON
        output["baseline_ma"] = output["mean_28"] * HORIZON
        if with_target:
            output["target_7_days"] = cumulative[ix+HORIZON+1] - cumulative[ix+1]
        parts.append(pd.DataFrame(output))
    if not parts:
        raise ValueError("Tidak ada kombinasi produk-gudang yang memenuhi riwayat minimum dan aktivitas.")
    result = pd.concat(parts, ignore_index=True)
    for col in NUMERIC + ["baseline_seasonal", "baseline_ma", "baseline_tsb"] + (["target_7_days"] if with_target else []):
        result[col] = result[col].astype("float32")
    return result.sort_values(["Origin", "Product_Code", "Warehouse"]).reset_index(drop=True)

def predict_new(source, model_bundle, origin):
    """Batch forecast with a saved sklearn pipeline; no retraining or future input."""
    origin = pd.Timestamp(origin).normalize()
    if origin.dayofweek != ORIGIN_WEEKDAY:
        raise ValueError("Model ini memprediksi mingguan; pilih tanggal hari Minggu.")
    cutoff = pd.Timestamp(model_bundle["training_cutoff"])
    if origin < cutoff:
        raise ValueError("Origin mendahului cutoff training model. Gunakan notebook untuk backtest.")
    raw = read_dataset(source)
    clean, audit = parse_dataset(raw)
    before = clean[clean["Date"] <= origin].copy()
    if before.empty:
        raise ValueError("Tidak ada data historis sebelum origin.")
    # Allow calendar completion on a Sunday with no transactions, but prohibit stale history.
    if (origin - before["Date"].max()).days > 7:
        raise ValueError("Data terlalu lama: catatan terbaru lebih dari 7 hari sebelum origin.")
    daily = aggregate_daily(before)
    f = make_features(daily, [origin], origin, with_target=False)
    pred = np.maximum(model_bundle["pipeline"].predict(f[model_bundle["features"]]), 0)
    result = f[KEYS + ["Origin", "Target_Start", "Target_End"]].copy()
    result["Predicted_Demand_7d"] = pred
    result["Estimated_Units"] = np.ceil(pred).astype("int64")
    result["Recent_28d_Positive_Days"] = f["positive_days_28"].astype(int)
    result["Historical_Days"] = f["age_days"].astype(int)
    return result, audit

def recommended_additional_stock(demand, stock, incoming=0, safety=0):
    """Optional decision support, not an actual stock prediction."""
    values = np.asarray([demand, stock, incoming, safety], dtype=float)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Kebutuhan, stok, barang masuk, dan safety stock harus valid dan nonnegatif.")
    return int(np.ceil(max(0.0, demand + safety - stock - incoming)))


class ScaledForecast:
    """Same underlying regressor, trained on partial volume-normalized target.
    Dynamic scaling uses only historical mean at prediction origin.
    """
    def __init__(self,pipeline,exponent=.35,scale_floor=50.0):
        self.pipeline=pipeline
        self.exponent=float(exponent)
        self.scale_floor=float(scale_floor)
    def scale(self,X):
        level=7*np.maximum(X["mean_84"].to_numpy(dtype=float),X["mean_182"].to_numpy(dtype=float))
        return np.maximum(level,self.scale_floor)**self.exponent
    def fit(self,X,y):
        self.pipeline.fit(X,np.asarray(y,dtype=float)/self.scale(X))
        return self
    def predict(self,X):
        return np.maximum(self.pipeline.predict(X)*self.scale(X),0)
    @property
    def named_steps(self):
        return self.pipeline.named_steps
    @property
    def steps(self):
        return self.pipeline.steps

class CalibratedForecast:
    """Convex blend of members of the SAME algorithm, with fixed validation calibration."""
    def __init__(self, members, weights, factor=1.0):
        self.members=list(members)
        self.weights=np.asarray(weights,dtype=float)
        self.factor=float(factor)
        if len(self.members)!=len(self.weights) or not np.isclose(self.weights.sum(),1.) or (self.weights<0).any() or self.factor<=0:
            raise ValueError("Invalid blend")
    def predict(self,X):
        return self.factor*sum(w*np.maximum(m.predict(X),0) for w,m in zip(self.weights,self.members))
