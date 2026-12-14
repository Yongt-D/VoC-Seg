"""Raster, GeoTIFF, CRS, valid-region (V), and array I/O utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple, Union

import numpy as np

try:
    import rasterio
except ImportError:
    rasterio = None  # type: ignore[assignment]

from .contracts import ArtifactReadError, SpatialMeta


def resolve_ref(ref: Optional[str], base_dir: Optional[Union[str, Path]] = None) -> Path:
    """Resolve a relative or explicit path consistently against `base_dir`."""
    if not ref or not str(ref).strip():
        raise ArtifactReadError("Empty or missing artifact/resource reference.")
    p = Path(ref)
    if p.is_absolute():
        return p
    if base_dir is None:
        return p.resolve()
    return (Path(base_dir) / p).resolve()


def _extract_valid_mask_override(
    valid_mask_ref: Optional[str],
    expected_shape: Tuple[int, int],
    base_dir: Optional[Union[str, Path]] = None,
) -> Optional[np.ndarray]:
    if not valid_mask_ref:
        return None
    vm = read_2d_array(valid_mask_ref, base_dir=base_dir)
    if vm.shape != expected_shape:
        raise ArtifactReadError(
            f"Explicit valid_mask shape {vm.shape} does not match image shape {expected_shape}."
        )
    return vm.astype(bool)


def read_2d_array(ref: str, base_dir: Optional[Union[str, Path]] = None) -> np.ndarray:
    """Read a 2D mask/probability raster from .npy or GeoTIFF/image via rasterio."""
    path = resolve_ref(ref, base_dir=base_dir)
    if not path.exists():
        raise ArtifactReadError(f"Artifact file not found: {path}")
    suffix = path.suffix.lower()
    try:
        if suffix == ".npy":
            arr = np.load(path, allow_pickle=False)
            if arr.ndim == 3 and arr.shape[0] == 1:
                arr = arr[0]
            if arr.ndim != 2:
                raise ArtifactReadError(f"Expected 2D array in {path}, got shape {arr.shape}")
            return arr
        if rasterio is not None:
            with rasterio.open(path) as src:
                arr = src.read(1)
                return arr
        if suffix in {".tif", ".tiff"}:
            try:
                import tifffile

                arr = tifffile.imread(str(path))
            except ImportError:
                from PIL import Image

                arr = np.asarray(Image.open(path))
            if arr.ndim == 3:
                arr = arr[..., 0] if arr.shape[-1] <= 4 else arr[0]
            if arr.ndim != 2:
                raise ArtifactReadError(f"Expected 2D array in {path}, got shape {arr.shape}")
            return arr
        from PIL import Image

        arr = np.asarray(Image.open(path))
        if arr.ndim == 3:
            arr = arr[..., 0]
        if arr.ndim != 2:
            raise ArtifactReadError(f"Expected 2D array in {path}, got shape {arr.shape}")
        return arr
    except ArtifactReadError:
        raise
    except Exception as exc:
        raise ArtifactReadError(f"Failed to read 2D artifact '{path}': {exc}") from exc


def write_mask_geotiff_or_npy(
    mask: np.ndarray,
    output_path: Union[str, Path],
    reference_raster_path: Optional[Union[str, Path]] = None,
) -> Path:
    """Save binary mask to GeoTIFF (preserving CRS/transform if reference is raster) or .npy."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    mask_u8 = mask.astype(np.uint8)
    if out.suffix.lower() in {".tif", ".tiff"} and reference_raster_path is not None and rasterio is not None:
        ref = Path(reference_raster_path)
        if ref.exists() and ref.suffix.lower() in {".tif", ".tiff"}:
            with rasterio.open(ref) as src:
                profile = src.profile.copy()
                profile.update(
                    dtype=rasterio.uint8,
                    count=1,
                    nodata=255,
                    compress="deflate",
                )
                with rasterio.open(out, "w", **profile) as dst:
                    dst.write(mask_u8, 1)
            return out
    if out.suffix.lower() != ".npy":
        out = out.with_suffix(".npy")
    np.save(out, mask_u8)
    return out


def read_image_and_spatial_meta(
    image_ref: str,
    base_dir: Optional[Union[str, Path]] = None,
    valid_mask_ref: Optional[str] = None,
    declared_resolution_m: Optional[float] = None,
    resolution_source: Optional[str] = None,
    allow_pixel_resolution_fallback: bool = False,
    label_semantic: str = "unknown",
) -> Tuple[np.ndarray, np.ndarray, SpatialMeta]:
    """Read an optical raster and compute trustworthy SpatialMeta + valid pixel mask V.

    Strict spatial rules:
    - Geographic CRS (degrees) is NEVER converted directly to planar m^2.
    - Missing CRS + missing verified resolution NEVER fills a default resolution.
    - Nodata and NaN pixels are excluded from V (never treated as non-building).
    """
    path = resolve_ref(image_ref, base_dir=base_dir)
    if not path.exists():
        raise ArtifactReadError(f"Image file not found: {path}")

    suffix = path.suffix.lower()
    if suffix == ".npy":
        try:
            data = np.load(path, allow_pickle=False)
        except Exception as exc:
            raise ArtifactReadError(f"Failed to read numpy image '{path}': {exc}") from exc
        if data.ndim == 2:
            height, width = data.shape
            valid_mask = np.isfinite(data)
        elif data.ndim == 3:
            # Accept (C, H, W)
            height, width = data.shape[1], data.shape[2]
            valid_mask = np.all(np.isfinite(data), axis=0)
        else:
            raise ArtifactReadError(f"Unsupported numpy image shape {data.shape} in '{path}'")
        crs_wkt = None
        crs_epsg = None
        is_projected = False
        is_geographic = False
        linear_units = None
        unit_factor = None
        pixel_w_m = None
        pixel_h_m = None
        pixel_area_m2 = None
        nodata_val = None
        area_authority, area_note, pixel_w_m, pixel_h_m, pixel_area_m2 = _resolve_fallback_area(
            declared_resolution_m, resolution_source, allow_pixel_resolution_fallback
        )
    elif rasterio is None:
        # Fallback reader when rasterio is unavailable (e.g., remote GPU env with tifffile/PIL)
        try:
            has_geotiff_tags = False
            if suffix in {".tif", ".tiff"}:
                try:
                    import tifffile

                    with tifffile.TiffFile(str(path)) as tf:
                        tag_names = {t.name for t in tf.pages[0].tags.values()}
                        has_geotiff_tags = any(
                            ("Geo" in n) or ("ModelPixelScale" in n) or ("ModelTiepoint" in n) for n in tag_names
                        )
                        arr = tf.asarray()
                except ImportError:
                    from PIL import Image

                    with Image.open(path) as im:
                        tags_v2 = getattr(im, "tag_v2", {}) or {}
                        # Standard GeoTIFF tag IDs: ModelPixelScale(33550), ModelTiepoint(33922),
                        # ModelTransformation(34264), GeoKeyDirectory(34735)
                        has_geotiff_tags = any(tid in tags_v2 for tid in (33550, 33922, 34264, 34735))
                        arr = np.asarray(im)
            else:
                from PIL import Image

                arr = np.asarray(Image.open(path))
            if arr.ndim == 2:
                data = arr[None, ...]
            elif arr.ndim == 3 and arr.shape[-1] in {1, 3, 4}:
                data = np.transpose(arr, (2, 0, 1))
            elif arr.ndim == 3:
                data = arr
            else:
                raise ArtifactReadError(f"Unsupported image shape {arr.shape} in '{path}'")
            height, width = int(data.shape[1]), int(data.shape[2])
            valid_mask = (
                np.all(np.isfinite(data), axis=0)
                if np.issubdtype(data.dtype, np.floating)
                else np.ones((height, width), dtype=bool)
            )
            crs_wkt = None
            crs_epsg = None
            is_projected = False
            is_geographic = False
            linear_units = None
            unit_factor = None
            nodata_val = None
            if has_geotiff_tags:
                # Refuse to guess CRS/units from raw tags without rasterio/PROJ
                area_authority = "unavailable"
                area_note = (
                    "GeoTIFF spatial tags detected but rasterio is not installed in this environment; "
                    "refusing to infer CRS/units without verified geospatial parser."
                )
                pixel_w_m = pixel_h_m = pixel_area_m2 = None
            else:
                area_authority, area_note, pixel_w_m, pixel_h_m, pixel_area_m2 = _resolve_fallback_area(
                    declared_resolution_m, resolution_source, allow_pixel_resolution_fallback
                )
        except ArtifactReadError:
            raise
        except Exception as exc:
            raise ArtifactReadError(f"Failed to read raster '{path}' via fallback loader: {exc}") from exc
    else:
        try:
            with rasterio.open(path) as src:
                data = src.read()  # (C, H, W)
                height, width = src.height, src.width
                nodata_val = float(src.nodata) if src.nodata is not None else None
                # Dataset mask combines nodata/alpha/internal masks
                valid_mask = src.dataset_mask() > 0
                if np.issubdtype(data.dtype, np.floating):
                    valid_mask &= np.all(np.isfinite(data), axis=0)
                if src.nodata is not None:
                    # Exclude pixels where ALL bands equal nodata (or any band equals nodata)
                    valid_mask &= ~np.any(data == src.nodata, axis=0)

                crs = src.crs
                crs_wkt = crs.to_wkt() if crs is not None else None
                crs_epsg = crs.to_epsg() if crs is not None else None
                is_projected = bool(crs.is_projected) if crs is not None else False
                is_geographic = bool(crs.is_geographic) if crs is not None else False
                linear_units = None
                unit_factor = None
                pixel_w_m = None
                pixel_h_m = None
                pixel_area_m2 = None

                if crs is not None and is_geographic:
                    area_authority = "unavailable"
                    area_note = (
                        "Geographic CRS (angular units/degrees) detected: planar m^2 area is "
                        "prohibited without verified reprojection or geodesic computation."
                    )
                elif crs is not None and is_projected:
                    try:
                        unit_name, factor = crs.linear_units_factor
                        linear_units = str(unit_name)
                        unit_factor = float(factor)
                    except Exception:
                        linear_units = None
                        unit_factor = None
                    t = src.transform
                    det = abs(float(t.a) * float(t.e) - float(t.b) * float(t.d))
                    if unit_factor is not None and unit_factor > 0 and det > 0:
                        pixel_w_m = float(np.hypot(t.a, t.d)) * unit_factor
                        pixel_h_m = float(np.hypot(t.b, t.e)) * unit_factor
                        pixel_area_m2 = det * (unit_factor ** 2)
                        area_authority = "projected_crs"
                        area_note = (
                            f"Derived from projected CRS (EPSG:{crs_epsg}, unit={linear_units}, "
                            f"factor={unit_factor}) affine determinant."
                        )
                    else:
                        area_authority = "unavailable"
                        area_note = "Projected CRS has missing/invalid linear unit factor or degenerate affine transform."
                else:
                    area_authority, area_note, pixel_w_m, pixel_h_m, pixel_area_m2 = _resolve_fallback_area(
                        declared_resolution_m, resolution_source, allow_pixel_resolution_fallback
                    )
        except ArtifactReadError:
            raise
        except Exception as exc:
            raise ArtifactReadError(f"Failed to open raster '{path}': {exc}") from exc

    override_vm = _extract_valid_mask_override(valid_mask_ref, (height, width), base_dir=base_dir)
    if override_vm is not None:
        valid_mask = valid_mask & override_vm

    total_px = int(height * width)
    valid_px = int(np.sum(valid_mask))
    valid_frac = float(valid_px / total_px) if total_px > 0 else 0.0

    meta = SpatialMeta(
        height=int(height),
        width=int(width),
        crs_wkt=crs_wkt,
        crs_epsg=crs_epsg,
        is_projected=is_projected,
        is_geographic=is_geographic,
        linear_units=linear_units,
        unit_to_meter_factor=unit_factor,
        pixel_width_m=pixel_w_m,
        pixel_height_m=pixel_h_m,
        pixel_area_m2=pixel_area_m2,
        area_authority=area_authority,
        area_authority_note=area_note,
        nodata_value=nodata_val,
        valid_pixel_count=valid_px,
        total_pixel_count=total_px,
        valid_fraction=valid_frac,
        label_semantic=label_semantic,
    )
    return data, valid_mask, meta


def _resolve_fallback_area(
    declared_resolution_m: Optional[float],
    resolution_source: Optional[str],
    allow_pixel_resolution_fallback: bool,
) -> Tuple[str, str, Optional[float], Optional[float], Optional[float]]:
    if (
        allow_pixel_resolution_fallback
        and declared_resolution_m is not None
        and float(declared_resolution_m) > 0.0
        and resolution_source
        and str(resolution_source).strip()
    ):
        res = float(declared_resolution_m)
        return (
            "verified_resolution_metadata",
            f"Planar approximation from verified resolution metadata ({res} m/px, source={resolution_source}).",
            res,
            res,
            res * res,
        )
    return (
        "unavailable",
        "Missing projected CRS and no verified resolution metadata; default resolution is forbidden.",
        None,
        None,
        None,
    )
