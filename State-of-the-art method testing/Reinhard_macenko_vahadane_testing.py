#------------------------------------------------------------------------------------------------------
#this for testing of Macenko et al, Reinhard et al and Vahadane et al. methods on our validation data set
#------------------------------------------------------------------------------------------------------


from tiatoolbox.tools.stainnorm import MacenkoNormalizer, ReinhardNormalizer, RuifrokNormalizer, VahadaneNormalizer
from PIL import Image
import staintools



target_img = staintools.read_image("F:/Oulu Univeristy/BME_Project/SOTA method testing/Target_images/A08_04B_patch_1.tiff")
source_img = staintools.read_image("F:/Oulu Univeristy/BME_Project/SOTA method testing/source_images/Adrenal_30_patch_5.tiff")

#--------------------------------------------------------------------------------------------------------
norm_macenko = MacenkoNormalizer()
norm_macenko.fit(target_img)
norm_img_macenko = norm_macenko.transform(source_img)


norm_img_macenko = Image.fromarray(norm_img_macenko.astype('uint8'))
norm_img_macenko.save("F:/Oulu Univeristy/BME_Project/SOTA method testing/Macenko/target_2_patch_1.tiff")

#---------------------------------------------------------------------------------------------------------------------

norm_reinhard = ReinhardNormalizer()
norm_reinhard.fit(target_img)
norm_reinhard= norm_reinhard.transform(source_img)


norm_reinhard = Image.fromarray(norm_reinhard.astype('uint8'))
norm_reinhard.save("F:/Oulu Univeristy/BME_Project/SOTA method testing/Reinhard/target_2_patch_1.tiff")

#---------------------------------------------------------------------------------------------------------------------

norm_RuifrokNormalizer = RuifrokNormalizer()
norm_RuifrokNormalizer.fit(target_img)
norm_RuifrokNormalizer= norm_RuifrokNormalizer.transform(source_img)


norm_RuifrokNormalizer = Image.fromarray(norm_RuifrokNormalizer.astype('uint8'))
norm_RuifrokNormalizer.save("F:/Oulu Univeristy/BME_Project/SOTA method testing/Ruifroik/target_2_patch_1.tiff")

#-------------------------------------------------------------------------------------------------------------------



norm_VahadaneNormalizer = VahadaneNormalizer()
norm_VahadaneNormalizer.fit(target_img)
norm_VahadaneNormalizer= norm_VahadaneNormalizer.transform(source_img)


norm_VahadaneNormalizer = Image.fromarray(norm_VahadaneNormalizer.astype('uint8'))
norm_VahadaneNormalizer.save("F:/Oulu Univeristy/BME_Project/SOTA method testing/Vahadane/target_2_patch_1.tiff")